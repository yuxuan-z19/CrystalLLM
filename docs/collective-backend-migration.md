# Migrating CrystalLLM to a New Collective Communication Backend (HCCL, PCCL, etc.)

> **Audience:** an autonomous agent (or engineer) executing a real port.
> **Goal of this doc:** explain *exactly* how the NCCL backend is wired into
> CrystalLLM today, then turn that into a step-by-step, check-listed workflow to
> bring up a different collective library — e.g. **HCCL**, **PCCL**, or 
> any vendor library that PyTorch can drive through a `torch.distributed` backend.
>
> **How to use it:** work top-to-bottom. Sections 1–5 are *reading* (build a
> mental model + inventory). Section 6 is a *decision*. Section 7 is a
> *questionnaire you must answer first*. Section 8 is the *executable workflow*
> with `- [ ]` checkboxes and a "Definition of Done" per phase. Do not start
> Section 8 tasks until every item in Section 7 is filled in.

---

## 1. What CrystalLLM actually does with a communication library

CrystalLLM emulates a large training job (e.g. 512 ranks) on a small physical
cluster. One **sandbox** node runs the real training framework; **assistant**
processes impersonate the remaining ranks and *replay* a recorded trace. The
whole system hinges on one hard requirement:

> The real training process (sandbox) must be able to form collective groups
> with assistant processes that **do not move real data** but still look like
> fully-populated peers on the wire, so the sandbox's real communicator blocks,
> completes, and times out exactly as it would on the full cluster.

There are three operating modes (see `README.artifact.md` §3.4–3.6). Knowing
which mode a piece of code serves tells you whether it even matters for a
backend port:

| Mode         | Sandbox communication                                                                                                                  | What must be backend-specific?                       |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| **capture**  | **None.** `init_process_group`/`new_group` are bypassed; a `CrystalFakeProcessGroup` is used; every collective is recorded to a trace. | Almost nothing — capture is **backend-agnostic**.    |
| **planning** | Real (e.g. NCCL) on the sandbox; assistants replay using the **fake/mock** build of the library.                                       | Assistant-side library + group-tagging + rendezvous. |
| **emulate**  | Same as planning, plus measured per-op durations.                                                                                      | Same surface as planning.                            |

**Key takeaway for the port:** the *capture* path is a pure-Python/`c10d`
mechanism and mostly survives a backend change untouched. The *planning/emulate*
(replay) path is where the real, backend-specific work lives, because the
assistants must handshake with the sandbox's real communicator at the
transport/bootstrap level. A stub that simply returns success is **not**
sufficient — the assistant must present as a wire-compatible peer.

---

## 2. The three integration layers (map)

NCCL is integrated through three cooperating layers. A backend port must address
the same three layers.

```
┌─────────────────────────────────────────────────────────────────────┐
│ Layer 3  Python package  crystalllm/src/crystalllm/                  │
│   nccl/      torch/     runner/     replay/     patch/               │
│   (lib paths +(trace/    (LD_       (parse &     (generic            │
│    bootstrap) fake PG)   PRELOAD)    replay)      arg/res patch)      │
├─────────────────────────────────────────────────────────────────────┤
│ Layer 2  PyTorch c10d patch                                          │
│   crystalllm/patches/pytorch-patch/distributed_c10d.py (+ .patch)    │
│   deployed by:  crystalllm-pytorch replace                           │
├─────────────────────────────────────────────────────────────────────┤
│ Layer 1  Vendored, patched collective library (C/C++)                │
│   nccl/  →  symlinked to  crystalllm/vendor/nccl                     │
│   compiled into 3 variants (base / fake / mock) by setup.py          │
└─────────────────────────────────────────────────────────────────────┘
```

### Layer 1 — Vendored, patched NCCL (`nccl/`)

A fork of NCCL lives at the repo root (`nccl/`) and is symlinked into the
package at `crystalllm/vendor/nccl` (gitignored; see `README.artifact.md`
§3.2.a). `setup.py` compiles it into **three** `.so` variants:

| Variant     | Build flags (`setup.py:_build_nccl`) | Macro                 | Consumed by                    | Purpose                                                                  |
| ----------- | ------------------------------------ | --------------------- | ------------------------------ | ------------------------------------------------------------------------ |
| `baseBuild` | (none)                               | —                     | sandbox (`TrainRunner`)        | Real NCCL semantics (Crystal code compiled out).                         |
| `fakeBuild` | `EMU_FAKE=1`                         | `EMU_FAKE`            | assistants (`AssistantRunner`) | Fake data plane: skip real transfers to emulated peers.                  |
| `mockBuild` | `EMU_FAKE=1 EMU_MOCK=1`              | `EMU_FAKE`+`EMU_MOCK` | assistants, large worlds       | Adds Redis-driven mock bootstrap to cut init cost/memory of huge groups. |

The flags are declared in `nccl/makefiles/common.mk` (default `EMU_FAKE ?= 0`,
`EMU_MOCK ?= 0`; and appended to `CXXFLAGS`/`NVCUFLAGS` as `-DEMU_FAKE=1` /
`-DEMU_MOCK=1`), and `EMU_MOCK` additionally links `-lhiredis` in
`nccl/src/Makefile`. Output `libnccl.so` for each variant is copied to
`src/crystalllm/nccl/lib/{baseBuild,fakeBuild,mockBuild}/` (gitignored build
output; `.gitignore` there ignores `lib/`).

### Layer 2 — PyTorch `c10d` patch

`crystalllm/patches/pytorch-patch/distributed_c10d.py` is a modified copy of
`torch/distributed/distributed_c10d.py`. `crystalllm-pytorch replace` backs up
the system file and installs the patched one (`scripts/crystalllm-pytorch`).
It injects hooks gated on environment variables; the important ones are tagged
`# [Crystal Patch]`. It is the bridge that makes `torch.distributed` calls
visible to Layer 3 (`crystalllm.torch`) and that tags process groups. See §4.

### Layer 3 — Python package

- `crystalllm/nccl/` — resolves the three `.so` paths (`util.py`) and drives
  Redis-based mock bootstrap (`mock_bootstrap.py`).
- `crystalllm/torch/` — capture/replay plumbing: fake process groups & work
  (`fake.py`), wrapper decorators (`wrapper.py`), the trace logger
  (`c10d_trace.py`), and the collective handler (`collective_handler.py`).
- `crystalllm/runner/` — spawns sandbox/assistant processes and sets
  `LD_PRELOAD` to the chosen `libnccl.so` variant.
- `crystalllm/replay/` — parses the trace and replays ops in assistant processes.
- `crystalllm/patch/` — a **generic**, backend-independent argument/return-value
  patch framework (not NCCL-specific).

---

## 3. The exact "seams" where NCCL is touched

This is the reference table an agent should port seam-by-seam. "Seam" = a
specific place where CrystalLLM depends on NCCL.

| #   | Seam                                  | Location                                                                                                                                                                                                   | Role                                                                 | Port action                                                                      |
| --- | ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| S1  | Library path resolution               | `crystalllm/nccl/util.py` (`get_base/fake/mock_lib_path`)                                                                                                                                                  | Return the right `.so`                                               | Add analog for the new lib filename(s)                                           |
| S2  | `LD_PRELOAD` selection                | `runner/train_runner.py:53` (base), `runner/assistant_runner.py:115-118` (fake/mock)                                                                                                                       | Inject the variant into each process                                 | Repoint to the new `.so`; verify preload actually intercepts the backend (§8 P3) |
| S3  | Build variants                        | `crystalllm/setup.py:_build_nccl`, `nccl/makefiles/common.mk`, `nccl/src/Makefile`                                                                                                                         | Compile base/fake/mock                                               | Re-implement equivalent `-D` flags + 3 builds in the new lib's build system      |
| S4  | Emulated-peer tag                     | `nccl/src/include/utils.h:34-42` (`crystalRealNeighbor`, `CRYSTAL_FAKE_HOSTID_MAGIC/MASK`); stamped in `init.cc:fillInfo:570`                                                                              | Distinguish real vs emulated peers                                   | Map onto the new lib's peer-identity field (§8 P5)                               |
| S5  | Fake data plane                       | `nccl/src/init.cc` ring/tree mode `:1073-1104`, dev struct copy `:530`; `include/device.h:168` (`enum crystalFakeMode`)                                                                                    | Mark edges Fake/SemiFake so kernels skip emulated transfers          | Re-implement in the new lib's topology/plan builder                              |
| S6  | Fake transport/proxy                  | `nccl/src/transport.cc:51,59`, `transport/net.cc:206,254`, `transport/p2p.cc:165`, `proxy.cc:558`                                                                                                          | Avoid connecting/proxying to fake peers                              | Re-implement in the new lib's transport/connection setup                         |
| S7  | Group description channel             | `distributed_c10d.py` `_new_process_group_helper` writes `group_desc` into `ncclConfig_t.commName` at **ctypes offset 48**; published to Redis in `init.cc:1508-1517` (`ncclRedisControlPublishGroupDesc`) | Tie each communicator to a logical group name                        | Replace with the new lib's config/label mechanism (§8 P4)                        |
| S8  | Redis mock bootstrap                  | `nccl/src/misc/redis_control.cc`, `include/redis_control.h`, `init.cc:2524-3231` (`mockInitTransports*`), exported `ncclRedisControlSetNeighbors`                                                          | Bootstrap large groups from Redis instead of full `ncclCommInitRank` | Port to the new lib's init/bootstrap path (optional; only for mock mode)         |
| S9  | Mock bootstrap orchestration (Python) | `crystalllm/nccl/mock_bootstrap.py` (`prepare_mock_bootstrap_redis`, `get_mock_node_hostid`, ctypes call to `_Z28ncclRedisControlSetNeighborsPKc`)                                                         | Compute member/proxy ranks, seed Redis, call into mock `.so`         | Mirror in new backend package; fix the exported symbol name                      |
| S10 | Mock host id                          | `assistant_runner.py:203` sets `NCCL_HOSTID=get_mock_node_hostid(...)`                                                                                                                                     | Fake node identity for emulated ranks                                | Use the new lib's equivalent env (e.g. device/host id)                           |
| S11 | Capture bypass                        | `distributed_c10d.py` `init_process_group`/`new_group`/`get_rank`/`get_world_size`/`is_initialized` under `CRYSTAL_C10D_CAPTURING`                                                                         | Replace real PG with `CrystalFakeProcessGroup`                       | **Backend-agnostic** — usually no change                                         |
| S12 | Collective tracing                    | `torch/c10d_trace.py` (`c10d_trace_writer`), `torch/collective_handler.py`, `torch/wrapper.py`                                                                                                             | Record/replay the op stream                                          | **Backend-agnostic** — same trace format                                         |
| S13 | Store sizing (mock)                   | `distributed_c10d.py` under `CRYSTAL_MOCK_NCCL_INIT_STORE_SIZE`; `runtime/rendezvous.py` (`CRYSTAL_MOCK_NCCL_SANDBOX_RANKS`/`MEMBER_RANKS`)                                                                | Shrink the rendezvous TCPStore for mock                              | Verify the new backend uses `TCPStore`/the same rendezvous                       |

> **Wire-compatibility caveat (most important).** S4–S8 live *inside* NCCL and
> make the assistant's `libnccl.so` interoperate with the sandbox's *real* NCCL
> at the transport/bootstrap level. NCCL is chosen precisely because its full
> source is available to patch. If the target library is closed-source, the
> in-source seams S4–S8 cannot be reproduced directly; you must fall back to
> Strategy A or C in §6.

---

## 4. How control-plane metadata (group identity) flows

Understanding this flow prevents the most common port bug (groups silently
mismatches between sandbox and assistants):

1. **Megatron / training framework** creates a group with a `group_desc` string
   (Crystal's convention is `"{NAME}-{rank}-{group_name}-{backend}"`, e.g.
   `DATA_PARALLEL_GROUP-0-9-nccl`).
2. **c10d patch** normalizes the per-rank field to `0` and writes the desc into
   `ncclConfig_t.commName` (S7, `distributed_c10d.py`). This is **NCCL-ABI
   specific** (offset 48 in `ncclConfig_v22700`).
3. **NCCL** hashes the comm (`commHash`) and, in mock builds, publishes
   `comm:<commHash>:groupDesc` to Redis (S8, `init.cc:1508`).
4. **Python orchestrator** (`mock_bootstrap.py`, S9) seeds
   `group:<groupDesc>:*` keys (ranks, neighbors, active/proxy) and calls
   `ncclRedisControlSetNeighbors(groupDesc)` in the mock `.so`.
5. **Redis** is the shared control plane (`CRYSTAL_REDIS_HOST/PORT`). Assistants
   read group config from Redis to fake the world.

For a new backend, you must reproduce an equivalent way to get a **stable,
rank-invariant group label** from the framework down to the library, and either
(a) reuse Redis the same way, or (b) map the label onto the backend's own
comm-config fields. See §8 Phase 4/6.

---

## 5. Environment variables & naming conventions

Backend-agnostic (do not change): `CRYSTAL_MODE` (`CAPTURE`/`EMULATE`),
`CRYSTAL_C10D_CAPTURING`, `CRYSTAL_C10D_PRINTING`,
`ENABLE_CRYSTAL_RUNTIME_PROFILER`, `CRYSTAL_LOG_DIR`, `CRYSTAL_WORKSPACE_DIR`.

NCCL-flavored (rename or re-point during a port):
- `CRYSTAL_REDIS_HOST` / `CRYSTAL_REDIS_PORT` — Redis control plane (generic).
- `CRYSTAL_MOCK_NCCL_SANDBOX_RANKS`, `CRYSTAL_MOCK_NCCL_MEMBER_RANKS`,
  `CRYSTAL_MOCK_NCCL_INIT_STORE_SIZE` — mock bootstrap knobs.
- `NCCL_HOSTID` — the fake host id (S10). This one is literally an NCCL env var.

**Recommended convention for the port:** introduce a backend token, e.g.
`CRYSTAL_MOCK_<BACKEND>_*` and a `CrystalCommBackend` enum/string
(`nccl` | `hccl` | `pccl` | …), and thread it through the runners and the c10d
patch so both backends can coexist. Keep `CRYSTAL_MODE`, capture and trace
variables shared across backends.

---

## 6. Choose a migration strategy

```
Is the target library's SOURCE available to fork & patch?
│
├─ YES ──────────────────────────────► Strategy B: Native in-source port (full fidelity)
│                                       Re-implement S3–S8 inside the forked library.
│                                       Best parity; most work. Use for HCCL if you
│                                       have Ascend HCCL source.
│
└─ NO (binary-only / closed) ──┐
                               │
   Does PyTorch bind it through a ProcessGroup you can intercept in Python
   (i.e. you can run capture-only, or replay via a CPU/gloo-style shim)?
   │
   ├─ YES ───────────────────► Strategy C: Capture + host-side replay (partial)
   │                           Ship capture (S11/S12 are agnostic). For replay,
   │                           emulate on a second, patchable backend (e.g. keep
   │                           NCCL assistants) or accept reduced fidelity.
   │
   └─ NO / need full parity ─► Strategy A: API shim ("lookalike" .so)
                               Build a fake <backend>.so exporting the real C API
                               (e.g. HcclAllReduce) that forwards real ranks to the
                               true library and emulates the rest. Highest risk:
                               you must match the backend's wire/rendezvous.
```

| Strategy                           | Fidelity                     | Effort  | When                                                              |
| ---------------------------------- | ---------------------------- | ------- | ----------------------------------------------------------------- |
| **B — Native in-source port**      | High (parity with NCCL)      | High    | You have the library source (HCCL open variants, PCCL if source). |
| **C — Capture + host-side replay** | Capture full; replay reduced | Low–Med | Quick win; binary-only backend; only need trace capture.          |
| **A — API shim**                   | Med–High                     | High    | Binary backend, but its rendezvous is reproducible.               |

For most real ports of a *vendor collective with source*, **Strategy B** is the
correct target. The rest of this doc assumes B, and calls out where A/C diverge.

---

## 7. Target-library discovery questionnaire (fill in FIRST)

Answer every line before touching code. Record answers in
`docs/backends/<backend>.md` (create it). These answers parameterize §8.

- [ ] **Q1 Library name & files:** shared object basename (e.g. `libhccl.so`?
      `libpccl.so`?) and any companion transport/plugin `.so`.
- [ ] **Q2 Source availability:** forkable source? commit pin? build system
      (Makefile/CMake/Bazel)?
- [ ] **Q3 C API surface:** the init/collective entry points and unique-id type
      (NCCL: `ncclGetUniqueId`, `ncclCommInitRank`, `ncclAllReduce`, …). List the
      HCCL/PCCL equivalents.
- [ ] **Q4 PyTorch binding:** which `torch.distributed` backend string
      (`nccl`/`hccl`/…) and the `ProcessGroup*` class (e.g. `torch_npu`'s
      `ProcessGroupHCCL`). How is the `.so` loaded — `LD_PRELOAD`, `dlopen` by
      path, or linked? **This decides whether S2 preload interception works.**
- [ ] **Q5 Group identity hook:** is there a comm-config field analogous to
      `ncclConfig_t.commName` that carries a user label per communicator? If not,
      how will you propagate `group_desc` (Redis-by-ranks? env? store?)?
- [ ] **Q6 Peer identity:** what internal field identifies a peer's host/device
      (NCCL uses `hostHash`)? Where can you stamp an "emulated" marker (S4)?
- [ ] **Q7 Topology/transport model:** does it build rings/trees/channels with
      connections you can mark fake (S5/S6)? Name the functions/files.
- [ ] **Q8 Bootstrap/rendezvous:** how do ranks discover each other
      (`TCPStore`? socket allgather? vendor fabric manager?)? Needed for mock
      bootstrap parity (S8/S13).
- [ ] **Q9 Device-kernel execution model:** are collectives driven by launched
      kernels the fake build must no-op, or host/proxy threads?
- [ ] **Q10 Version/ABI:** the struct version token (NCCL: `ncclConfig_v22700`,
      offset 48) for any ctypes/ABI injection.

If Q2 is "no source" → switch to Strategy A/C and note why in the backend doc.

---

## 8. Migration workflow (phased)

> Work phase by phase. Commit after each "Definition of Done". Keep NCCL fully
> working behind the backend token from §5 so you can A/B against it.

### Phase 0 — Baseline & scaffolding
- [ ] Run the existing NCCL capture→planning→emulate once end-to-end and record
      timings as the comparison baseline.
- [ ] Introduce a backend selector (`CRYSTAL_COMM_BACKEND`, default `nccl`) in
      `crystalllm/src/crystalllm/util.py` and read it in the runners and
      `nccl/util.py`. No behavior change when set to `nccl`.
- [ ] Create `docs/backends/<backend>.md` and paste the answered §7 questionnaire.

**DoD:** NCCL still works unchanged; the backend token exists and is plumbed
through; questionnaire recorded.

### Phase 1 — Vendor & build the target library (S3)
- [ ] Fork the target source; symlink/copy it into `crystalllm/vendor/<backend>`
      (mirror `vendor/nccl`); add it to `.gitignore` if appropriate.
- [ ] Add two compile-time switches equivalent to `EMU_FAKE`/`EMU_MOCK`
      (`-DEMU_FAKE=1`, `-DEMU_MOCK=1`) to the target's build flags, mirroring
      `nccl/makefiles/common.mk`. Link `hiredis` for mock, mirroring
      `nccl/src/Makefile:56-58`.
- [ ] Extend `setup.py` with a `<backend>` build routine that produces
      `baseBuild`/`fakeBuild`/`mockBuild` of the target `.so`, copying into
      `src/crystalllm/<backend>/lib/<variant>/`. Reuse the version/SM helpers
      (`_get_*_version`) or add backend-specific version parsing.
- [ ] Update `package_data` in `setup.py` and add a `clean_<backend>` command
      mirroring `CleanNCCL`.

**DoD:** `python setup.py bdist_wheel` builds all three variants; the wheel
contains `src/crystalllm/<backend>/lib/{base,fake,mock}Build/lib<backend>.so`.

### Phase 2 — Python backend package (S1, S9)
- [ ] Create `crystalllm/src/crystalllm/<backend>/` mirroring `nccl/`:
      `__init__.py`, `util.py` (`get_base/fake/mock_lib_path` for the new `.so`),
      and `mock_bootstrap.py` if mock mode is targeted.
- [ ] In `mock_bootstrap.py`, fix the exported-symbol name used by ctypes
      (`nccl/mock_bootstrap.py:25` uses the C++-mangled
      `_Z28ncclRedisControlSetNeighborsPKc`); use the target's mangled/extern "C"
      symbol. Keep the Redis key schema (`group:<desc>:*`,
      `comm:<hash>:groupDesc`) identical so replay logic is shared.

**DoD:** `from crystalllm.<backend> import get_fake_lib_path` returns a real path
for all three variants.

### Phase 3 — Runner / preload wiring (S2, S10)
- [ ] In `train_runner.py` and `assistant_runner.py`, select the `.so` and env by
      backend token: base → sandbox, fake/mock → assistant (mirror
      `assistant_runner.py:115-118`).
- [ ] **Critical (Q4):** if the backend is loaded by absolute path or `dlopen`
      (common for `torch_npu`/`libhccl`), `LD_PRELOAD` may not intercept it. Then
      either (a) override the resolved lib path via the backend's own env
      (e.g. point its loader at your fake `.so`), or (b) patch the loader path in
      the c10d/npu integration. Document the mechanism chosen.
- [ ] Replace `NCCL_HOSTID` (S10, `assistant_runner.py:203`) with the target's
      host/device-id env, and keep the deterministic
      `get_mock_node_hostid`-style value.

**DoD:** launching a training command with the backend token sets the correct
preload/env; confirm with `cat /proc/<pid>/maps | grep lib<backend>`.

### Phase 4 — c10d patch: group tagging & capture (S7, S11, S13)
- [ ] Confirm capture mode (`CRYSTAL_C10D_CAPTURING`) works unchanged — it does
      not call the real backend (S11). Run a capture with the backend selected and
      verify `trace_<R>.log.gz` and `graph/` are produced (§3.4 of the artifact).
- [ ] Replace the `ncclConfig_t.commName` ctypes injection
      (`distributed_c10d.py`, offset 48) with the target's per-comm label
      mechanism (Q5). If none exists, publish `commHash→groupDesc` directly from
      Python/Redis keyed on the group, instead of via the config struct.
- [ ] Update the `--backend` token used in `group_desc`
      (`…-{backend}`) so normalization to rank `0` still yields one Redis key.
- [ ] Gate all new branches on the backend token so the NCCL path is byte-for-byte
      unchanged.

**DoD:** planning run reaches the assistants with correct per-group Redis keys for
the new backend (inspect Redis: `keys group:*`).

### Phase 5 — Fake data plane (S4, S5, S6) — Strategy B
- [ ] Port `crystalRealNeighbor`-style peer tagging (S4) into the target's
      peer-info fill path (NCCL: `init.cc:fillInfo` stamps `hostHash`).
- [ ] Port the fake/SemiFake edge marking (S5) into the target's topology/plan
      builder (NCCL: `init.cc` ring/tree mode block, `device.h` enum) so
      emulated edges skip real transfer while real edges still run.
- [ ] Port the connection/proxy skips (S6) into the target's transport setup
      (NCCL: `transport.cc`, `transport/net.cc`, `proxy.cc`).
- [ ] Ensure the fake build still performs the target's **real bootstrap** for
      real edges so it stays wire-compatible with the sandbox (§3 caveat).

**DoD:** planning sandbox completes iterations with assistants in fake mode and
no hangs/timeouts; collective counts in the sandbox log match the baseline.

### Phase 6 — Mock bootstrap (S8, optional)
- [ ] Port the Redis control helpers (`redis_control.cc/.h`) — most are
      backend-agnostic; swap `ncclResult_t`/`ncclCalloc`/`ncclGetEnv` for the
      target's utilities (or vendor small shims).
- [ ] Port `ncclRedisControlSetNeighbors` + the `mockInitTransports*` path (S8)
      into the target's init, reading group config from Redis instead of a full
      bootstrap; publish `commHash→groupDesc` at comm creation.
- [ ] Reuse `mock_bootstrap.py`'s rank/neighbor computation (S9) unchanged.

**DoD:** `enable_mock_nccl_bootstrap`-equivalent flag engages for large worlds
(mirrors `entry/run.py:579` threshold) with materially lower assistant init cost.

### Phase 7 — Replay / trace format (S12)
- [ ] No trace-format change expected — it records `torch.distributed` function
      names + shapes + group metadata in `c10d_trace.py`. Verify the backend
      exercises the **same set** of collective functions
      (`isend, irecv, broadcast, all_reduce, all_gather_into_tensor,
      _all_gather_base, reduce_scatter_tensor, _reduce_scatter_base,
      all_to_all_single, barrier`; see `c10d_trace.py:124-135`). Add any new
      collective the backend surfaces (and extend `print_operation` + the replay
      handler accordingly).
- [ ] Confirm the assistant replay path
      (`replay/assistant.py`, `replay/parser.py`) is backend-agnostic except for
      `CRYSTAL_MOCK_NCCL_*` env names (rendezvous).

**DoD:** emulate run reproduces the trace op sequence with the new backend.

### Phase 8 — Verification & sign-off
See §9. Run the full matrix and compare to the Phase 0 baseline.

---

## 9. Verification & validation

Run in this order; each gate must pass before the next.

1. **Build gate** — `python setup.py bdist_wheel`; verify 3 variants exist (§8 P1
   DoD) for the new backend.
2. **Capture gate** — capture with the backend token. Expect
   `trace_<R>.log.gz` (nonzero) + `graph_<R>.json.gz` per rank; `grep -c
   NEW_GROUP` on `trace_0.log.gz` matches the baseline group count.
3. **Preload gate** — `grep lib<backend> /proc/<sandbox_pid>/maps` shows the
   intended variant loaded for sandbox vs assistant respectively.
4. **Planning gate** — one sandbox node completes all iterations with assistants in
   fake mode, no NCCL/backend timeout, collective counts aligned to baseline.
5. **Emulate gate** — full replay completes; per-iteration timings within the
   tolerance you define against the NCCL baseline for the same logical case.
6. **Regression gate** — repeat 1–5 with the token set to `nccl`; NCCL must be
   bit-identical in behavior to before the port.

---

## 10. Known blockers & hard problems (checklist)

- [ ] **Source availability** (Q2). If binary-only → S4–S8 impossible; use A/C.
- [ ] **Loader interception** (Q4). `dlopen`-by-path backends defeat `LD_PRELOAD`;
      solve in Phase 3 or the group tagging won't ever reach the library.
- [ ] **No `commName`-like field** (Q5). Falls back to Redis-by-ranks; ensure the
      label is rank-invariant so one logical group = one key.
- [ ] **Rendezvous mismatch** (Q8/S13). The mock TCPStore sizing trick is NCCL/
      `torch`-specific; verify the backend's discovery uses `TCPStore` too.
- [ ] **Device-kernel no-op** (Q9). Fake mode must neutralize launched kernels on
      emulated edges or you get hangs / wrong data.
- [ ] **Mixed-backend worlds.** Sandbox (real backend X) and assistants (fake
      backend X) must be the *same* backend; cross-backend (NCCL↔HCCL) handshake
      is unsupported — do not mix within one run.
- [ ] **Version/ABI drift.** The offset-48 trick already breaks across PyTorch/NCCL
      versions (see `README.artifact.md` §1). Recompute for the target ABI.

---

## 11. One-page port checklist

```
[ ] Q1–Q10 answered (docs/backends/<backend>.md)
[ ] Strategy chosen (A / B / C)
[ ] P0 baseline captured + backend token plumbed through
[ ] P1 vendored lib builds base/fake/mock variants
[ ] P2 crystalllm/<backend>/ util + (mock_bootstrap)
[ ] P3 runners select the right .so; preload actually intercepts
[ ] P4 c10d group tagging + capture verified for backend
[ ] P5 fake data plane (peer tag, edge mode, transport skip)
[ ] P6 mock bootstrap via Redis (optional, large worlds)
[ ] P7 trace/replay format verified
[ ] P8 verification gates pass (build/capture/preload/planning/emulate/regression)
```

---

## 12. References (start here)

- `README.artifact.md` — modes, roles, reproduction steps, env expectations.
- `crystalllm/setup.py` — `_build_nccl`, `_get_nccl_version`, `CleanNCCL`.
- `crystalllm/src/crystalllm/nccl/util.py` — variant lib paths (S1).
- `crystalllm/src/crystalllm/nccl/mock_bootstrap.py` — Redis bootstrap (S9).
- `crystalllm/src/crystalllm/runner/{train_runner,assistant_runner}.py` — preload (S2, S10).
- `crystalllm/patches/pytorch-patch/distributed_c10d.py` — capture + commName (S7, S11, S13).
- `crystalllm/src/crystalllm/torch/{c10d_trace,collective_handler,fake,wrapper}.py` — capture/replay (S12).
- `nccl/src/init.cc`, `transport.cc`, `transport/{net,p2p}.cc`, `proxy.cc`,
  `include/{utils,device,redis_control}.h`, `misc/redis_control.cc` — C seams (S4–S8).
- `nccl/makefiles/common.mk`, `nccl/src/Makefile` — build flags (S3).
