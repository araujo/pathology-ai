# AGDX Deployment and Validation Runbook (SPEC-009 Unit 005)

**Status:** **Finalized in Unit 005-A (2026-12-04) for architecture review.** Nothing in this runbook has been executed, and it authorizes nothing. It does not provision or modify any server. Unit 005-B (execution on the target) is not authorized.
**Spec:** `.claude/specs/009-005-linux-multi-gpu-validation.md`
**Inventory:** `.claude/architecture/009-005-hardware-inventory-checklist.md`

**Before any step below**
- G9-ORCHESTRATION must be approved; it was, with conditions, on 2026-12-04.
- Unit 005 must be authorized in writing, naming the host, operator, date window and input tiers.
- A registry entry, with its campaign binding, must be committed in `projects/spec009/hardware-validation-authorizations.yaml` (§6). The proposal `projects/spec009/proposed/hwval-agdx-campaign.proposed.yaml` is **inactive** until then.

**Always prohibited:** production CUDA, real-cohort extraction or training, SurGen retraining, WSI downloads (unless separately authorized), and changes to SPEC-008, the C2-bound files or the default identity version.

**Roles**
- **Host owner:** grants access and GPUs.
- **Operator:** has sudo; provisions the group, accounts and namespace.
- **Validation users:** `user-1` and `user-2`, both unprivileged.
- **Reviewer:** approves each gate.

## 0. Pre-flight decisions (reviewer)

| Item | Needed before |
|---|---|
| Inventory reviewed (Q-V1); the topology is one host, or each host is treated independently | §1 |
| Registry authorization id, for example `hwval-YYYYMMDD-agdx` (Q-V2) | §6 |
| Input tiers (A/B, or C as well) (Q-V7) | §5 |
| Redaction policy (Q-V8): **decided 2026-12-04**, salted hashes and placeholders; raw inventory and the salt never committed | §10 |
| O-G5 fix (Q-V10) and O-G3 harness (Q-V11): implemented in Unit 005-A; to be accepted and committed | §7 |
| Use of F-CZI-01 (SurGen-archive origin) as a tier C fixture (Q-V18); proposed: no | §5 |

## 1. Inventory

Run Tier 1 of the inventory checklist on every candidate host. Stop if any "explicitly unsupported" item applies. Record F1–F15 (redacted). Schedule only the matrix rows that the free, whole, identical GPUs allow.

## 2. Environment setup (validation user, no root)

```bash
# Local filesystem (ext4/xfs) only; never NFS for anything below.
export PAI=/data/<user>/pathology-ai          # repository checkout (local disk)
export PAI_RUNS=/data/<user>/pai-runs         # run roots: ledgers, stores, checkpoints
git clone <origin> "$PAI" && cd "$PAI"
git checkout <approved commit>                # the exact commit named in the authorization
git status --short                            # must be empty
# uv (user install), then the locked environment; no ad-hoc upgrades
uv --version || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --frozen                              # uses uv.lock: torch==2.14.1, timm, readers
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

**Checks**
- The torch wheel's CUDA build must be supported by the driver (F6). If not, **stop**. Do not change the driver, and do not change torch outside the lockfile. Report to the reviewer.
- `uv sync --frozen` must not modify `uv.lock`; check with `git status`.
- Tier 2 of the inventory runs now (inside the authorized session).

## 3. Shared lock namespaces (operator, once per host)

One directory serves both the **GPU allocation locks** and the **storage admission authority** (O-C4, O-C5, O-G2). Every participating ledger on the host must use the same directory, in `shared` mode. **Independent or wrongly configured namespaces defeat coordination.** There is no protection against applications that do not participate, or against processes that deliberately ignore the locks.

```bash
# operator (sudo); names are proposals
sudo groupadd --system pathology-gpu
sudo usermod -aG pathology-gpu user-1
sudo usermod -aG pathology-gpu user-2
sudo install -d -o root -g pathology-gpu -m 2770 /srv/pathology-ai/device-locks
stat -c '%A %U:%G' /srv/pathology-ai/device-locks      # expect drwxrws--- root:pathology-gpu
stat -f -c '%T' /srv/pathology-ai/device-locks         # expect ext2/ext3 (ext4) or xfs
```

**Each validation user**, in a new login so that the group membership applies:

```bash
export PATHOLOGY_AI_DEVICE_LOCK_DIR=/srv/pathology-ai/device-locks
export PATHOLOGY_AI_DEVICE_LOCK_MODE=shared
```

**Rules**
- Never create lock files by hand. Never run `flock` or `touch` in the namespace: lock files must be `0660` in the namespace group, and the supervisor creates them that way.
- Never delete or replace lock files (S-7).
- A misconfiguration fails closed with `DEVICE_LOCK_NAMESPACE` at supervisor start-up, before anything is written.

### 3.1 Protected source namespace (required for managed multi-user deployment; C-A1)

WSI sources must sit where researchers can read but never modify them during extraction (spec 009-005 §13.2). A descriptor binding alone detects in-place writes; this namespace prevents them for every non-owner.

```bash
# operator, once per host (sudo); pai-data is a dedicated data-owner account, not a validation user
sudo useradd --system --no-create-home pai-data 2>/dev/null || true
sudo install -d -o pai-data -g pathology-gpu -m 2755 /srv/pathology-ai/sources
# place fixtures/slides as pai-data, read-only for everyone else:
sudo install -o pai-data -g pathology-gpu -m 0444 <file> /srv/pathology-ai/sources/
getfacl -R /srv/pathology-ai/sources 2>/dev/null | grep -v '^#' | sort -u   # no entry may grant w
# every validation user and supervisor shell:
export PATHOLOGY_AI_PROTECTED_SOURCES=required
export PATHOLOGY_AI_HW_PROTECTED_SOURCE_ROOT=/srv/pathology-ai/sources   # L07 (Unit 005-C)
```

With the policy set, a source outside such a namespace (or any ancestor writable by a group, by others or by the worker's own account) is refused with `JOB_INPUT_INTEGRITY` before anything is read for extraction.

## 4. Storage configuration

- **Run roots, stores and checkpoints** live on a local ext4 or xfs filesystem (F8). Network and unknown filesystem types are refused.
- **One storage pool per filesystem** (`st_dev`). All ledgers writing to a pool must use the shared namespace of §3; otherwise reservations are not coordinated.
- **Admission reserve:** `--reserve` (default 10 GiB) and `--reserve-fraction` (default 0.05). Set the reserve so that other users of the filesystem keep their headroom.
- **Validation directory layout** (per user):

```text
$PAI_RUNS/<stage>/           run root (ledger.sqlite, attempts/, inbox/, .locks/)
$PAI_RUNS/<stage>/stores/    embedding stores (--output)
$PAI_RUNS/<stage>/ckpt/      MIL checkpoints
$PAI_RUNS/checkpoints/uni/   UNI weights (0640), outside every run root
```

## 5. Checkpoint and inputs (only with authorization)

**UNI weights** are downloaded by the operator, who holds accepted gated access to `MahmoodLab/UNI`.
- Revision `b55a5ec`, `pytorch_model.bin`, 1,213,527,781 bytes; CC-BY-NC-ND-4.0, non-commercial research only.
- Verify against the SHA-256 pinned in `plugins/models/uni.py` before use. A mismatch is refused, never patched.
- Never commit, copy into evidence or redistribute the weights.
- Point `PATHOLOGY_AI_CHECKPOINTS` at the checkpoint directory.
- Any Hugging Face token stays in the operator's environment only. Never write it to a file in the repository or in evidence.

**Inputs**
- Tier A/B: synthetic tiles and synthetic slides, generated by the tests; nothing to download.
- Tier C: only under the campaign authorization (C-A2), ≤ 2 real WSI fixtures, verified by SHA-256 before use: F-SVS-01 (`ed92d5a9…`, CC0) and F-CZI-01 (`8634d055…`, CC-BY-4.0; from the SurGen archive, **engineering fixture only**: no label, no SurGen artifact touched, independent output roots). Both are already held on the engineering host; nothing else is downloaded. Place them in the protected source namespace (§3.1).

## 6. Engineering authorization

1. The reviewer approves the campaign. The entry of `projects/spec009/proposed/hwval-agdx-campaign.proposed.yaml` is copied into the registry with every `<TO BE SET …>` value filled: id, approver and date, the **full commit id** of the approved code, the validity window, the GPU models and salted UUID hashes from the reviewed Tier 1 inventory. It is committed on the engineering host; the validation host checks out exactly that commit.
2. The loader (`infrastructure/authorizations.py`) validates the binding and refuses it outside its validity window. The hardware harness (`tests/hardware_support.gate`) refuses, before each test: an operation not listed, a different or dirty code revision, a GPU model or UUID not listed, a test exceeding the patch or storage limits, and a GPU-hour budget that would be exceeded (`$EV/budget.json`).
3. The binding never permits scientific training (`scientific_training: false` is required), production CUDA, or any numerical policy other than `strict-fp32@1`.
4. In each validation shell:

```bash
export PATHOLOGY_AI_HW_VALIDATION_AUTHORIZATION=hwval-YYYYMMDD-agdx
export PATHOLOGY_AI_HW_EVIDENCE_DIR="$EV/raw"          # redacted JSON per test (required)
export PATHOLOGY_AI_HW_REDACTION_SALT="<operator secret; never committed>"
export PATHOLOGY_AI_HW_RUN_ROOT="$PAI_RUNS"            # local ext4/xfs (V14, V15)
export PATHOLOGY_AI_UNI_CHECKPOINT="$PAI_CKPT/uni/pytorch_model.bin"   # mode 0640; UNI tests only
# V09–V11 only:
export PATHOLOGY_AI_HW_SECOND_USER=<user-2> PATHOLOGY_AI_HW_SHARED_NAMESPACE=/srv/pathology-ai/device-locks
export PATHOLOGY_AI_HW_SHARED_ROOT=/srv/pathology-ai/runs   # 2770, group pathology-gpu
```

## 7. Validation commands (order)

Always set `export CUBLAS_WORKSPACE_CONFIG=:4096:8`. The orchestrator also sets it for its own workers. Run every suite under `nohup`/`tmux`, and record the start time, end time and exit code.

```bash
cd "$PAI"
# V14  S-1 Linux certification (CPU only; no GPU needed)
uv run pytest -q -rs -p no:cacheprovider                                    | tee "$EV/linux-default.txt"
PATHOLOGY_AI_STRESS_TRIALS=100 uv run pytest -q -rs -m "stress or hardkill" | tee "$EV/linux-stress.txt"
uv run ruff check . && uv run ruff format --check . && uv run mypy        | tee "$EV/linux-static.txt"

# Unit 005-A harness checks on the target (CPU): catalog, scenarios, source binding (V15 unit part)
uv run pytest -q -rs tests/unit/test_hardware_catalog.py tests/unit/test_source_binding.py \
    tests/integration/test_hardware_scenarios_local.py tests/integration/test_orchestration_source_integrity.py \
    tests/integration/test_orchestration_timeouts.py                     | tee "$EV/linux-005A.txt"

# B01–B12, V01–V07, V12–V15  (each test picks its GPUs by UUID; workloads run in fresh processes)
uv run pytest -rs -m "cuda and not multi_gpu" tests/unit/test_torch_encoders.py tests/integration/test_identity_v2_hardware.py \
    tests/integration/test_numerics_hardware.py tests/integration/test_hardware_validation.py \
    tests/integration/test_orchestration_hardware.py                     | tee "$EV/hw-1gpu.txt"
uv run pytest -rs -m multi_gpu tests/integration/test_identity_v2_hardware.py tests/integration/test_numerics_hardware.py \
    tests/integration/test_hardware_validation.py                        | tee "$EV/hw-2gpu.txt"

# Unit 005-C Linux WSI-integrity acceptance (L01–L07; no GPU)
uv run pytest -rs tests/integration/test_linux_source_integrity.py tests/unit/test_source_binding.py \
    tests/integration/test_orchestration_source_integrity.py | tee "$EV/linux-source-integrity.txt"

# B13–B17 progressive stages (1, 2, 4, 8, 16 as the hardware allows; the rest stay BLOCKED)
uv run pytest -rs tests/integration/test_orchestration_hardware.py      | tee "$EV/hw-stages.txt"

# V09–V11  multi-user: run as user-1; the tests drive user-2 through `sudo -n -u $PATHOLOGY_AI_HW_SECOND_USER`
#          (the operator grants user-1 a sudoers rule limited to running the project interpreter as user-2).
uv run pytest -rs tests/integration/test_hardware_validation.py -k "v09 or v10 or v11" | tee "$EV/hw-multiuser.txt"
```

**Reading results.** Every run ends with a `SPEC-009 validation status` block: BLOCKED BY HARDWARE, BLOCKED BY AUTHORIZATION, BLOCKED BY DEPLOYMENT PREREQUISITES and FAILED are counted apart and are never hardware validation results. The campaign ledger `$PATHOLOGY_AI_HW_EVIDENCE_DIR/budget.json` holds the GPU-seconds, slides, patches and storage charged per test; a test exceeding its declaration fails with `BUDGET`.

**Execution order and stop conditions.** Run V14 first; stop on any failure. Then B02 and V01–V03 (device and settings), then B01, B05–B12, then pairwise tests, then the stages. A test failing with a `FINDING-*` class stops the campaign (TASK-009-005 §6): report it; never rerun with changed settings. `BLOCKED BY HARDWARE` rows are listed, never reported as passed.

**Manual orchestration (optional, same composition as the stage tests):**

```bash
pathology-ai-orchestrate submit --run "$PAI_RUNS/s2" --pipeline wsi-patch-embedding-uni@2.0.0 \
    --slides stage2-slides.csv --device cuda --authorization "$PATHOLOGY_AI_HW_VALIDATION_AUTHORIZATION" \
    --output "$PAI_RUNS/s2/stores" --wall-time 3600
pathology-ai-orchestrate run    --run "$PAI_RUNS/s2" --gpus <uuid-a>,<uuid-b> --device-lock-mode shared
pathology-ai-orchestrate status --run "$PAI_RUNS/s2" --json > "$EV/s2-status.json"
pathology-ai-orchestrate report --run "$PAI_RUNS/s2" --out "$EV/s2-report.md"
```

**Sampling** during the stages (read-only), each to its own file under `$EV`:
- `nvidia-smi dmon -s um -d 1`
- `free -m -s 5`
- `/proc/diskstats` snapshots, or `iostat -x 5` if installed

## 8. Failure diagnostics

| Symptom | Look at | Typical cause / action |
|---|---|---|
| `DEVICE_LOCK_NAMESPACE` at start-up | `stat` of the namespace and its lock files; `id` | Wrong mode, owner or group; user not in the group (re-login); symlink. **Operator** fixes the provisioning; never `chmod` lock files ad hoc |
| Jobs stay `QUEUED` with `device-busy-elsewhere` | `status`; other users' ledgers | Another ledger holds the GPU, which is correct. Wait, or choose other GPUs |
| `storage-pool-owned-elsewhere` | Owner record in the namespace; the other ledger's `status` | Another ledger is the admission authority for this filesystem. Wait until its writers finish |
| `BLOCKED (device-mismatch)`, slot quarantined | Attempt log; `CUDA_VISIBLE_DEVICES`; Tier 2 UUIDs | UUID spelling or visibility mismatch. Investigate, then `unquarantine` (an operator decision) |
| `BLOCKED (authorization)` | Registry file at the checked-out commit; the env variable | Missing or misspelt id. Never bypass |
| `NUMERICAL_PREFLIGHT` | Worker environment | `CUBLAS_WORKSPACE_CONFIG` missing or changed at interpreter start |
| `NONDETERMINISTIC_OPERATION` | Attempt log (operator name) | A kernel without a deterministic implementation. **Report; no fallback, no warn-only** |
| `ACCELERATOR_OUT_OF_MEMORY` | `nvidia-smi`; other workloads | Terminal. Never change the batch size or numerics on retry; report |
| `STORAGE_CAPACITY` / `BLOCKED (storage-check)` (SIGBUS) | `df -h`; reservations in `status` | Disk pressure. Free space by operator decision only; nothing is auto-deleted |
| `ownership-unknown` | Events; `ps -o pid,lstart` | The supervisor refused to signal an unverifiable pid (correct). The operator verifies by hand |
| `JOB_INPUT_INTEGRITY` | Bound SHA-256 vs the file; the attempt's `input-verified` record (`source_binding`) | An input changed after submission or during the run (Unit 005-A refuses replacement, symlink substitution and in-place writes). Also raised when no binding mechanism exists (`unverifiable`): the source must be a regular file on a local filesystem. Resubmit with the correct input; never edit the ledger |
| `bound-source-discarded` event | Attempt directory | Normal after a killed worker: the supervisor removed its private source view (macOS clone; on Linux there is nothing on disk) |
| Corrupt store or checkpoint | `inspect`; Unit 001 verify | `BLOCKED` by design (Q-O5). No automatic discard; destructive recovery needs explicit authorization |

**General diagnostics**
- `pathology-ai-orchestrate inspect --run R <job>` shows the spec, attempts and events.
- Each attempt's log is at `R/attempts/<attempt>/`.
- `report` gives failure classes and incidents.

## 9. Safe shutdown

The supervisor has no shutdown handler of its own. **Stopping the supervisor never stops workers.** Workers are independent sessions holding their GPU and attempt locks; a later `run` or `reconcile` adopts them.

**Orderly shutdown (preferred)**
1. Stop submitting new work.
2. `pathology-ai-orchestrate cancel --run R --all-queued`.
3. Either let the active jobs finish (`run` without `--follow` exits when idle), or `cancel --run R <job>` each active job. Cancellation is cooperative at a chunk boundary, with SIGKILL after `--grace`.
4. Confirm with `status --run R`: no `RUNNING`/`CANCELLING` jobs. Check that `nvidia-smi --query-compute-apps` shows no worker of this user.
5. Collect evidence (§10). Leave the run roots in place until the reviewer closes the gate.

**Emergency**
- Interrupt the supervisor (Ctrl-C). Workers continue.
- To stop the GPUs immediately, the operator may SIGKILL worker processes. Unit 001 semantics make this recoverable: partial stores are resumed on the same GPU later, and MIL restarts from the beginning.
- Afterwards, run `pathology-ai-orchestrate reconcile --run R` before anything else.

**Never**
- Delete lock files, ledgers or partial artifacts to "clean up".
- Edit `ledger.sqlite`.
- Reuse a run root of another user.

## 10. Evidence collection

`$EV` is a local evidence directory, for example `$PAI_RUNS/evidence/`. Copy to the engineering host **only** after redaction:
- hostnames, usernames and home paths → placeholders;
- GPU UUIDs → salted short hashes (Q-V8);
- no tokens.

**Collect**
- the redacted Tier 1 and Tier 2 inventory;
- the pytest summaries (`-rs` tails with counts and every skip reason);
- the B01–B17 and V01–V15 result table, with digests and distributions;
- per-stage `report` (Markdown + JSON) and sampled metrics as CSV;
- the exact commit, `uv.lock` SHA-256 and environment variables (names and values, redacted);
- the per-test JSON files written by the harness under `$PATHOLOGY_AI_HW_EVIDENCE_DIR` (already redacted and checked by `assert_redacted`) and `budget.json`;
- a confirmation that no orphan workers remain and every run root is listed.

**Never collect:** embeddings, weights, tiles, checkpoints, WSI bytes or ledgers containing host paths. Ledgers stay on the host.

Evidence is committed under `.claude/reports/evidence/009-005-*/` with the Unit 005 report, after review.

## 11. Supported and unsupported configurations (unchanged by Unit 005-A)

- **Supported:** one Linux host, N ≥ 1 whole NVIDIA GPUs, local ext4/xfs for run roots, stores, checkpoints and both lock namespaces (device locks and storage admission share the operator-provisioned namespace, O-G2).
- **Unsupported:** multi-node execution; MIG or vGPU; writable run roots, stores or namespaces on network or FUSE filesystems; supervisors and workers in different PID namespaces. WSI sources on network storage are unsupported (Q-V16, decided 2026-12-04; revisited in SPEC-010): sources must reside on supported local filesystems. Container-based execution is outside the Unit 005 certification scope (Q-V12).
