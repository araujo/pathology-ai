# ADR-010B — Independent Researcher Instances and Project Isolation

**Status:** Accepted with conditions (G10-ARCHITECTURE, 2026-12-06). D-13, D-14 and D-15 decided (D8). Conditions C-D1 and C-D4 recorded 2026-12-07 (D9). D1 (project layout) and D5 (project isolation) implemented by Unit 010-002 with the amendment in D10 (G10-PROJECT **APPROVED WITH CONDITIONS**, 2026-12-08; P-1 approved, P-2 and P-3 approved with conditions); D2–D4 and the F-10-1 grant implemented by Unit 010-004 (TASK-010-004, 2026-12-09; D11); G10-INSTANCE **APPROVED WITH CONDITIONS** (TASK-010-004-C, 2026-12-09), consolidated under C-I1 … C-I5 (D12); **G10-INSTANCE APPROVED** (final, TASK-011-000, 2026-12-10): I-1 … I-10 individually ratified, DC-1 … DC-4 ratified subject to SPEC-011 requirements (D13). Nothing in this ADR is implemented by Unit 010-001.
**Date:** 2026-12-06
**Related:** SPEC-010, report 010-readiness-assessment (§8, §9, §12), SPEC-009 §12 (O-G2, O-C4, O-C5, N-4 … N-6, I-6), ADR-009A, ADR-009C, spec 009-005 §13 (source namespace threat model)

## Context

AGDX is reached through notebooks with a terminal, not SSH. Each researcher works in their own assigned environment. The direction is explicit: no centralized application, API, web server or experiment-management service, and no assumption of administrator privileges, of access to every physical GPU, or of an operator-managed shared lock directory.

SPEC-009 Unit 004 designed a **managed multi-user deployment**: one operator-provisioned shared device-lock namespace (O-G2, O-C4 `shared` mode), one storage admission authority per filesystem whose coordination files live in that namespace (O-C5), and an optional protected source namespace owned by an operator account (C-A1). Those guarantees remain valid for that deployment. They cannot be assumed in a notebook environment.

Every AGDX fact (filesystem types, GPU grant model, session lifetime, driver) is **UNVERIFIED**: 005-B inventory is deferred.

## Decisions

### D1 — The deployment unit is an independent researcher instance

An instance is one researcher's checkout (or installed environment) plus one **instance root** in storage that the researcher alone writes. It contains:

```text
<instance root>/
  locks/            private device-lock and storage-pool namespace (0700, owned by the researcher)
  cache/embeddings/ optional, content-addressed store cache shared by this researcher's projects
  projects/<project_id>/
    project.yaml    research-project/1
    dataset/        or a reference to a dataset directory
    artifacts/{datasets,splits,stores,checkpoints,predictions,runs,reports}
```

No component talks to another instance. Nothing requires a daemon, a server or a central registry. The existing CLIs are the only entry points; SPEC-011's Makefile wraps them.

### D2 — Locks: private mode, inside the instance

The instance sets `PATHOLOGY_AI_DEVICE_LOCK_DIR=<instance root>/locks` and uses `private` mode (the existing default, `infrastructure/gpu_inventory.py`). The host-wide default `/var/tmp/pathology-ai/device-locks` is not used by instances, because on a shared host another user may own it and private mode then refuses it.

**Consequence, stated plainly:** device locks and storage-pool admission coordinate the processes **of one instance**. Two researchers are not coordinated by the framework. This is acceptable only when:

- the notebook environment grants GPUs to one researcher at a time (exclusive grant visible through `CUDA_VISIBLE_DEVICES` or device isolation), and
- storage capacity is allocated per researcher (quota or dedicated volume), or the researcher accepts the risk that free-space admission sees only their own reservations.

The managed multi-user deployment of SPEC-009 (shared namespace) remains the supported way to share GPUs and storage between researchers on one host. It needs an operator and is out of SPEC-010's scope.

### D3 — Devices: only what the environment grants; never all physical GPUs by default

- The project declares a device **kind** and **count**, never a physical index or UUID.
- **The GPU grant must be explicit.** An instance uses only GPUs allowed by **every** restriction present (their intersection; D8 / D-15):
  1. `CUDA_VISIBLE_DEVICES` set by the notebook environment (existing restriction, `infrastructure/gpu_inventory.py` `restrict_to_visible`). An empty value or `-1` means no GPU;
  2. an instance-local grant file (`<instance root>/gpu-grant.yaml`, machine-specific, never part of a project or a digest) listing the granted GPU UUIDs, written by the researcher from what the environment documents as theirs.
  With neither, the instance has **zero GPUs**. A grant file never widens `CUDA_VISIBLE_DEVICES`. It never falls back to every device `nvidia-smi` lists.
- **Finding F-10-1 (production analogue of F-B7).** Today `build_slots(gpus="all")` with `CUDA_VISIBLE_DEVICES` unset selects every GPU that `nvidia-smi` reports on the host (`infrastructure/gpu_inventory.py` `build_slots`). That is correct for an operator-managed host and wrong for a researcher instance. Unit 010-004 makes the instance profile refuse `all` without an explicit grant. The SPEC-009 supervisor's behaviour for operator deployments is unchanged.
- The requested count must not exceed the granted set; fewer granted GPUs than requested is a refusal at `validate`, not a silent downgrade.
- MIG-form `CUDA_VISIBLE_DEVICES` entries are refused by the existing inventory ("refusing to guess"), and MIG, vGPU and container execution are outside Unit 005 certification (Q-V12). Whether AGDX grants whole GPUs or MIG slices is UNVERIFIED (decision D-14).
- The framework never enumerates or touches GPUs outside the granted set.
- **F-B7 itself** (the hardware-validation harness `tests/hardware_support.pick`) is not changed by SPEC-010: it is a mandatory correction before hardware certification (SPEC-009 §12 P-3), and it does not block any SPEC-010 contract because the harness is not on the researcher path.
- **CUDA scientific execution stays prohibited** (N-6, Q-N6, I-6) until G9-GPU-VALIDATION and a separate authorization. A project requesting CUDA is refused with that reason at `validate`, not at run time.

### D4 — Storage: local work root required

Ledgers (SQLite WAL), `flock` locks and embedding stores require a local POSIX filesystem (`infrastructure/filesystems.py`). The project `validate` step checks the filesystem of the instance root and every artifact root:

- network or cluster filesystem (NFS, Lustre, GPFS, BeeGFS, CephFS, …): **refused** (existing denylist);
- `tmpfs` or `overlay`: **refused unless acknowledged** in the project file (`ephemeral_storage_acknowledged: true`), because artifacts may be lost with the container (finding F-B1);
- unknown type: refused (existing fail-closed rule).

WSI sources follow SPEC-009 Q-V16: **they must reside on supported local filesystems**. A source on a network or cluster filesystem is refused by `validate`. Q-V16 deferred remote-source support to SPEC-010; it is open decision D-13 (report 010 §12). Lifting it would need, at least, evidence that `/proc/self/fd` source binding resolves to the verified inode and detects in-place writes on the mount type concerned.

### D5 — Project isolation

- `project_id` is a token. Every experiment name, ledger, report and generated table is qualified by it.
- Every output path is resolved (symlinks followed) and must lie under the project's own `artifacts/` root, except store reads from the declared cache. Anything else is refused before work starts.
- Writers stay write-once (existing). An identical re-run reuses verified artifacts; a different input under the same name is refused (existing `ExperimentConflictError` behaviour).
- The embedding cache is content-addressed by store id. A project may read any compatible store in it; reuse is accepted only through `MILDatasetService.verify` and the compatibility key, never by file name. Two projects writing the same store id are serialized by the existing single-writer lock.

### D6 — Source protection: detect, do not require

`PATHOLOGY_AI_PROTECTED_SOURCES=required` (C-A1) needs sources owned by another account. A researcher who owns their data copy cannot meet it. Instances leave it unset. Source binding still isolates replacement and detects in-place writes on Linux. The residual risk (the researcher modifying their own sources during extraction) is the researcher's, and is documented.

### D7 — Session lifetime

Extraction resumes chunk-wise from durable stores (existing). Interrupted MIL training restarts from the beginning (N-8). Whether processes survive a notebook disconnect is UNVERIFIED; the prerequisites document tells researchers to run long jobs from the notebook terminal with output redirected to the project's `runs/` directory, and to re-run the same command to resume.

### D8 — Decisions D-13, D-14, D-15 (G10-ARCHITECTURE, 2026-12-06)

- **D-13:** local WSI sources only for R1; remote sources deferred until a concrete dataset or deployment requirement justifies them. Writable roots, ledgers and locks keep the local-filesystem requirement. Unsupported filesystems are never enabled silently.
- **D-14:** certification scope revisited in the researcher deployment phase; it must cover the actual notebook environment. Bare-metal certification is never presented as certification of containerized, MIG or vGPU environments.
- **D-15:** explicit grants as in D3, refined:
  - the **effective grant** is the intersection of every restriction present: the environment (`CUDA_VISIBLE_DEVICES`, including empty and `-1` = no GPU) and the instance grant file. Neither can widen the other; with no restriction at all the grant is empty;
  - requests above the effective grant are rejected; CUDA never falls back silently to CPU;
  - **trust boundary:** the notebook resource allocator decides which GPUs a researcher may use. The framework only narrows what it is given. A grant file records the researcher's statement of their allocation; it is not proof of exclusive ownership or of any authorization, and the framework does not verify it against the allocator;
  - the SPEC-009 operator-managed mode (supervisor `--gpus all|none|UUIDs` on a managed host) is unchanged.

### D9 — Conditions C-D1 and C-D4 (architecture review, recorded 2026-12-07)

**C-D1 — Execution and release boundaries.**
- CPU functional acceptance (G10-RELEASE-CPU) and scientific GPU release (G10-RELEASE-GPU) are separate gates.
- AGDX inventory is not a prerequisite for SPEC-010 or SPEC-011 development.
- Scientific CUDA execution stays prohibited until the applicable hardware validation (G9-GPU-VALIDATION) and a scientific authorization (N-6) exist.
- F-B7 remains a mandatory correction before hardware certification (SPEC-009 §12 P-3).
- F-10-1 remains assigned to Unit 010-004.

**C-D4 — Researcher isolation.**
- The independent-instance architecture (D1) is preserved: no centralized service, API, container orchestration or shared experiment manager is introduced.
- A private lock namespace (D2) coordinates the processes of one instance only; it gives no cross-researcher GPU or storage coordination, and no document may claim it does.
- An instance never assumes access to every physical GPU (D3, D8).

Requirements carried to later units (not implemented in Unit 010-001):

| Unit | Requirement |
|---|---|
| 010-002 | The project CLI is a local command over local files; no server, daemon, registry or shared state between instances. Project validation refuses `device: cuda` while scientific CUDA is prohibited (C-D1). Isolation statements in generated reports say that coordination is per instance (C-D4) |
| 010-004 | F-10-1: explicit grants as in D3/D8, zero GPUs without one, intersection of restrictions, no silent CUDA→CPU fallback. Preflight states that the private lock namespace does not coordinate researchers. Fake GPU inventories only; no NVIDIA workload |

### D10 — Unit 010-002 amendment (2026-12-07; ratified at G10-PROJECT, 2026-12-08)

- **Project file name (P-1, APPROVED).** The canonical researcher project file is `research-project.yaml`, not `project.yaml`; SPEC-001 `project.yaml` discovery is preserved unchanged and SPEC-011 uses `research-project.yaml`. Reason: the platform loads every `projects/**/project.yaml` as a SPEC-001 `ProjectDefinition`, whose contract must not change. The layout of D1 is otherwise kept; `runs/` holds execution attempts, extraction indexes, generated stage configurations and the experiment and evaluation records, and the artifact root carries an ownership marker (`.project/owner.json`) and a project lock (`.locks/project.lock`).
- **D5 as implemented.** The artifact root must resolve strictly inside the project directory; inputs (dataset directory, WSI roots, cache) and the artifact root must be disjoint; a project inside another project is refused; the root is claimed once by one project id. The embedding cache is read through read-only opens only and a cached store is used only when its header equals the run's header, it is finalized and verified, and its finalized manifest equals the one the run derives (reference `.claude/architecture/010-research-project-contract.md` §6–§7). This is application-level isolation, not operating-system security isolation.
- **Execution.** A research project runs identity version 1 on CPU in-process and acquires no GPU; it imports no GPU inventory, supervisor or worker. D3 grants (F-10-1) remain Unit 010-004.
- **Service placement (P-2, APPROVED WITH CONDITIONS).** `infrastructure/research_project_service.py` does operational composition only: project-file loading, filesystem layout, locking, configuration generation and coordination of the existing services. Contract values, identities, record invariants, execution status and report facts are domain rules (`domain/research_project.py`); task binding, split, MIL training and evaluation, embedding and store rules stay in their existing domain and application modules and are called, not re-implemented. Verified 2026-12-08 (reference §10).
- **Fixture pipeline (P-3, APPROVED WITH CONDITIONS).** `wsi-patch-embedding-fixture@1.0.0` is for synthetic testing and engineering validation only. Its placeholder `checkpoint_sha256` is not a digest and never verifies; a research project must declare a 64-hex digest, which `extract` checks against the checkpoint bytes before any store is written; every output of the `torch-fixture` encoder carries `encoder_synthetic` and forces `execution_status: engineering` (reference §10).

## Unsupported configurations (documented, refused where detectable)

| Configuration | Behaviour |
|---|---|
| Instance or artifact root on a network or cluster filesystem | Refused |
| WSI sources on a network or cluster filesystem | Refused (Q-V16) until D-13 is decided |
| GPUs requested without an explicit grant (`CUDA_VISIBLE_DEVICES` or instance grant file) | Refused; the instance has zero GPUs (F-10-1) |
| MIG-form device grants | Refused by the existing inventory; outside certification (Q-V12) |
| Ephemeral root without acknowledgement | Refused |
| Two researchers sharing one instance root | Unsupported; refused when the lock namespace is owned by another user |
| Two instances sharing GPUs without an exclusive grant | Unsupported; not detectable |
| CUDA execution | Refused until G9-GPU-VALIDATION + authorization |
| Physical GPU indexes or UUIDs in a project file | Refused |
| Output paths outside the project root | Refused |

## Consequences

- Positive: no administrator, daemon or operator namespace is needed; each researcher is self-contained.
- Positive: every SPEC-009 single-host guarantee holds inside an instance.
- Negative: no cross-researcher coordination of GPUs or disk. This is a deliberate scope limit, and depends on the notebook environment's grant model (UNVERIFIED).
- Negative: environments whose only writable storage is a network filesystem cannot run extraction or training.

## Open questions (for G10-ARCHITECTURE)

Report §12: D-1 (release without GPU certification), D-7 (embedding reuse scope), D-11 (source protection), D-13 (remote WSI sources), D-14 (certification scope for containerized / MIG notebook environments), D-15 (instance GPU grant file).

### D11 — Unit 010-004 implementation (TASK-010-004, 2026-12-09; G10-INSTANCE approved with conditions, D12)

Authority: `.claude/prompts/010-004-independent-instance-execution.md`. Report: `.claude/reports/010-004-implementation-report.md` (decisions I-1 … I-10 for ratification).

- **Activation (D1, D2).** `$PATHOLOGY_AI_INSTANCE_ROOT` names the instance root (absolute, existing, owned by the researcher, not group- or world-writable). Without it every SPEC-009 behaviour is unchanged.
- **Grants (D3, D8, F-10-1).** `infrastructure/gpu_grant.py`: `CUDA_VISIBLE_DEVICES` and `<root>/gpu-grant.yaml` (`pathology-ai.gpu-grant/1`, UUIDs, optional statement). No restriction → zero GPUs. A file naming a GPU outside the environment's set is **refused** (a conflict, never silently intersected), so a file only narrows. Requests are `none`, `all` (= the grant; refused when empty) or a count ≤ the grant; physical identifiers in a request are refused; nothing falls back to CPU. Applied by `pathology-ai-orchestrate run|reconcile` in the instance profile (engineering, identity v2). **Research projects are not given GPUs** (C-D1, N-6) and the project modules import no GPU inventory. *Correction (D12): the `pathology-ai-project` process loads the GPU inventory, supervisor and worker modules through `bootstrap`; no GPU is listed, no slot built and CUDA never initialized (runtime test).*
- **Locks (D2).** The supervisor's instance profile uses `<root>/locks` in private mode; the shared mode and a different `$PATHOLOGY_AI_DEVICE_LOCK_DIR` / `--device-lock-dir` are refused. The namespace coordinates one instance only.
- **Storage (D4, D-13).** `infrastructure/instance.py` preflight for every project command that writes (`init`, `extract`, `train`, `evaluate`, `report`; reported by `validate`) and for the supervisor's instance profile: Linux ext4 / XFS supported; tmpfs / overlay only with `artifacts.ephemeral_storage_acknowledged: true` (engineering; not a certification; persistence not promised); network, cluster, FUSE, other and undeterminable types refused (writable roots and read roots alike; remote WSI sources refused in R1); macOS APFS / HFS+ accepted as the engineering host. Ownership, write and read permissions checked. Free space at or below the reserve (`$PATHOLOGY_AI_STORAGE_RESERVE_BYTES`, default SPEC-009 `StorageReserve`) is refused; the extraction upper-bound estimate is a warning, not a quota.
- **Unchanged:** D5 isolation (010-002), D6 (detect, do not require), D7 (chunk resume; MIL restarts from the beginning), the SPEC-009 operator-managed mode, F-B7 (not implemented), the scientific CUDA prohibition.

### D12 — Architecture review of Unit 010-004 and consolidation (TASK-010-004-C, 2026-12-09)

Authority: `.claude/prompts/010-004-C-instance-consolidation.md` (persisted verbatim). Verdict: `bd4a938` accepted; G10-FORMATS approved with conditions; Unit 010-004 accepted for consolidation; **G10-INSTANCE APPROVED WITH CONDITIONS**; G10-RELEASE-CPU, G10-RELEASE-GPU, G9-GPU-VALIDATION PENDING. The reviewer ratified the decisions on explicit GPU grants, conflicting-grant refusal, operator-mode preservation, independent instances, local filesystem restrictions and recovery semantics; the complete I-1 … I-10 table is resubmitted for individual review (report 010-004 Part C), none is assumed ratified by omission.

Consolidation (report 010-004 Part C):

- **C-I1 extraction-index compatibility.** The index names no reader semantics, so an index written before the Unit 010-003 reader correction was reused as-is. Now every command that reuses an index (`extract`, `train`, `evaluate`, `report`) re-derives each slide's store identity with the current reader (tissue, plan, patch manifest; nothing encoded) and accepts the index only if every slide derives exactly the finalized store it names; otherwise `PROJECT_PROVENANCE` with the remedy (move the index aside, re-extract). Nothing is deleted, rewritten or migrated; no identity, schema or default identity version changed. `plan` only reads the index.
- **C-I2 storage reserve.** Default max(10 GiB, 5 % of capacity) and the exact-bytes override `$PATHOLOGY_AI_STORAGE_RESERVE_BYTES` kept; the override now accepts ASCII digits only (a non-ASCII digit previously reached `int()` unguarded); refusals state bytes and GiB, the reserve source, and a dedicated reason when the reserve exceeds the volume; the report states the reserve is a threshold, not a reservation, and that `statvfs` does not see quotas.
- **C-I3 profile activation.** The profile is active exactly when `$PATHOLOGY_AI_INSTANCE_ROOT` is set; any invalid value (empty included) is refused before GPU discovery, never treated as unset. The researcher entry point never lists GPUs or initializes CUDA in either profile. SPEC-011 wrappers must activate the profile explicitly and fail closed (inventory §6.5).
- **C-I4** final validation and **C-I5** interface inventory: report 010-004 Part C; `.claude/architecture/011-researcher-interface-inventory.md`.

### D13 — Final approval of Unit 010-004 (TASK-011-000, 2026-12-10)

Authority: `.claude/prompts/011-000-spec-010-closure-and-researcher-experience.md`. **Unit 010-004 APPROVED; G10-INSTANCE APPROVED**; C-I1 … C-I5 and A1 … A20 accepted; SPEC-010 R1 implementation complete. G10-RELEASE-CPU, G10-RELEASE-GPU and G9-GPU-VALIDATION remain PENDING. Not an operational AGDX release.

- **I-1 … I-10 individually ratified** as recorded in D11 and report 010-004 §16 (activation by `$PATHOLOGY_AI_INSTANCE_ROOT`, set-but-invalid refused; conflicting grant files refused; `all` with an empty grant refused; instance requests `none`/`all`/count; grants govern only the supervisor's instance profile and research projects stay CPU-only; Linux ext4/XFS allowlist; read roots under the same policy, remote sources refused; refusal only at the reserve with the estimate as a warning; preflight for every project; acknowledgement in the project file, operational).
- **DC-1 … DC-4 ratified subject to SPEC-011**: index verification in every reusing command but not in `plan` (DC-1), with SPEC-011 R-11-3 forbidding any status that claims verified reuse from an index's existence; stale indexes refused, never moved (DC-2); `validate` exit 0 with preflight refusals (DC-3), with SPEC-011 R-11-2 deciding readiness from structured output; `bootstrap` imports kept, the guarantee stated in calls (DC-4).
- **Clarification (ephemeral storage).** The acknowledgement (`artifacts.ephemeral_storage_acknowledged: true`) permits **engineering execution only**. As implemented it converts the tmpfs/overlay refusal into a preflight warning ("engineering use only"); it does not set `execution_status: engineering` nor refuse `intended_use: research`. This is recorded as SPEC-011 finding R-11-6; until resolved, no run on acknowledged ephemeral storage is research evidence.

