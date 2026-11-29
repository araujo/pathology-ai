# TASK-009-001 — Storage and Concurrency Safety (SPEC-009 Unit 001)

**Status:** Completed. Accepted at G9-STORAGE (approved with conditions S-1 … S-9 on 2026-11-29; see SPEC-009 §12 and report 009-001 §13).
**Closes:** G1 (writer exclusion), G2 (temporary names), G5 (experiment claim and atomic checkpoint publication). Starts G10 (test infrastructure).
**Gate on completion:** G9-STORAGE: APPROVED WITH CONDITIONS (2026-11-29)
**Baseline:** `main` at `73fd6fc8dca910257705bb7bedc25c29060f647e`

## 1. Authoritative documents

Read before starting:

1. `.claude/specs/009-multi-gpu-execution-architecture.md` (§7, §10 Unit 001, §12–§14)
2. `.claude/adr/009C-identity-versioning-and-artifact-preservation.md` (D1, D5, D6)
3. `.claude/adr/009A-device-identity-and-hardware-compatibility.md` and `009B-strict-fp32-precision.md`. These are context only; nothing in them is implemented here.
4. `.claude/reports/009-multi-gpu-readiness-report.md` (§3 areas 4, 6 and 7; probes P4, P6 and P7)
5. SPEC-005 / ADR-005 (store format), SPEC-007 / ADR-007 (checkpoints)

If any of them is missing, or contradicts this task, stop and report.

## 2. Objective

Make every durable artifact write safe against concurrent writers in different processes and threads on one host.

Every interleaving must end in one of two ways:
- one complete, verified artifact;
- typed refusals for the other writers.

Without changing:
- any store, checkpoint or document format;
- any byte of the artifacts produced;
- any identity or digest.

## 3. Hard constraints

**Preserve**
- Formats and bytes stay unchanged: `embedding-store/1`, `embedding-manifest/1`, `embedding-chunk/1`, `mil-checkpoint/1`, every `write_once` document (including SPEC-008 cohort manifests and WSI inventories), store ids and every digest.
- Existing test assertions are not changed. Allowed: adding markers to existing tests, and adding new tests.

**Do not change**
- No identity or numerics changes; those belong to Units 002 and 003.
- SPEC-008 protocol values, `c2-binding.json` and every file it lists are not modified.

**Do not do**
- No WSI download, no real extraction or training. Use synthetic fixtures only; the smoke E2E check (§8.6) is opt-in and read-only.
- No new dependencies: standard library only (`fcntl`, `os`, `secrets`, `errno`, `threading`, `weakref`).
- No Redis, Celery, Kubernetes, Slurm or network filesystem support. Local POSIX filesystems only (APFS, ext4, xfs).
- No automatic deletion or replacement of a corrupt or complete artifact.
- No commit, no push. C2 stays paused and Phase D stays unstarted.

## 4. Step 0 — Capture the goldens at the baseline (before any code change)

1. Confirm that HEAD is `73fd6fc` and that the tree is clean, apart from the SPEC-009 documents.
2. Using fixed synthetic fixtures, compute and save the following under `tests/fixtures/spec009/goldens-v1.json`, a new test fixture:
   - for `make_header()`-style stores: store id, run identity, chunk-record bytes (SHA-256 of each `chunks/*.json`), `header.json` SHA-256, content digest and manifest digest;
   - for the `tests/mil_support` binary cohort: dataset digest, split digest, experiment identity, checkpoint id, descriptor digest and `weights.bin` SHA-256;
   - for one `write_once` document of each kind (dataset, split, predictions, cohort manifest, inventory): the SHA-256 of its bytes.
3. Record the full-suite result twice: in the default environment (expected 719/53) and with the SurGen roots set (expected 720/52).

These goldens are the reference for acceptance criterion A5.

## 5. Design

### 5.1 New module `infrastructure/locking.py`

**Public API**

```python
class ExclusiveFileLock:
    """One exclusive, non-blocking flock on a persistent lock file. Never unlinks it."""
    def __init__(self, path: Path, *, purpose: str) -> None: ...
    def acquire(self) -> None: ...      # raises LockBusy (internal) or StorageLockError
    def release(self) -> None: ...      # idempotent
    def held(self) -> bool: ...
    def __enter__/__exit__: ...
```

**Lock lifecycle**

1. **Directory.** `path.parent.mkdir(exist_ok=True)`. If it was created by this call, `fsync` its parent.
2. **Open.** `os.open(path, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0o644)`. Never use `O_TRUNC`.
3. **Lock.** `fcntl.flock(fd, LOCK_EX | LOCK_NB)`:
   - `EWOULDBLOCK`/`EAGAIN`: close the fd and signal *busy*. The caller maps it to the domain-specific busy error.
   - `ENOLCK`, `EOPNOTSUPP`, `EINVAL`: close the fd and raise `StorageLockError` ("filesystem does not support flock; only local POSIX filesystems are supported").
4. **Inode check.** `os.fstat(fd)` must equal `os.stat(path, follow_symlinks=False)` in `(st_dev, st_ino)` and be a regular file. Otherwise unlock, close and raise `StorageLockError` ("lock file was replaced or removed externally"). Do not retry.
5. **No holder record.** *Revised by review:* lock files are never truncated or written, so no diagnostic holder record is stored in them. Busy errors name the artifact only.
6. **Fork guard.**
   - Remember `os.getpid()`. Every operation on a store or claim owned by the lock first checks that the pid is unchanged; if it has changed, it raises `StorageLockError` ("used after fork").
   - An `os.register_at_fork(after_in_child=…)` hook closes every inherited lock descriptor in the child **without** `LOCK_UN`. The child therefore cannot prolong the parent's lock (its reference is gone), cannot release it (it never unlocks), and does not own it (the pid check).
   - A `fork` child's `release()` only closes its copy. A `weakref.finalize` copied into the child is detached, so that it cannot close a reused descriptor number.
   - Supported start methods are `spawn`, `forkserver` and `exec`, which never inherit the descriptor because it is non-inheritable and close-on-exec. `fork` is handled safely as described.
7. **Release.** `flock(LOCK_UN)`, then `close`. It is idempotent and runs on `close()`, `__exit__` and exception paths. A `weakref.finalize` also closes the fd if the owner is garbage-collected while still holding it.
8. **SIGKILL.** No code is involved: the kernel closes the fd and releases the lock.
9. **Never unlink.** No code path ever unlinks, renames or replaces a lock file. Lock files persist and are reused.

**In-process registry.** A module-level registry maps `(st_dev, st_ino)` to the holder.
- The same holder object may re-acquire (reentrant depth counter).
- A different holder in the same process gets *busy*. This matches what `flock` does across descriptors, but fails fast without a syscall race.

### 5.2 Typed errors (`domain/errors.py`)

| Class | Base | Code | Raised when |
|---|---|---|---|
| `EmbeddingStoreBusyError` | `EmbeddingStoreError` | `EMBEDDING_STORE_BUSY` | another writer holds the store lock |
| `ExperimentBusyError` | `DomainError` | `EXPERIMENT_BUSY` | another process or holder holds the experiment claim |
| `StorageLockError` | `DomainError` | `STORAGE_LOCK` | the lock file was replaced, flock is unsupported, or a lock was used after fork |
| `StorageIOError` | `DomainError`, `OSError` | `STORAGE_IO` | any `OSError` inside the store, checkpoint or document write paths (`ENOSPC`, `EIO`, `EROFS`, `EACCES`, …). It carries `errno`, the operation, and the path relative to its root. Combining `DomainError` and `OSError` was verified to work on this host |

**Unchanged errors:** `EmbeddingStoreConflictError`, `EmbeddingStoreCorruptError`, `ExperimentConflictError` and `CheckpointIntegrityError` keep their semantics.

**Error registry.** If an error-code registry or documentation test exists, extend it.

### 5.3 Embedding store (`infrastructure/embedding_store.py`)

**Lock location**
- The store lock is `<root>/.locks/<store_id>.lock`. It sits outside the store directory, so v1 store directories are never written into (ADR-009C D1).

**`NumpyEmbeddingStoreProvider.open(header, recovery)`, new order**
1. Validate the store id (unchanged).
2. **Acquire the store lock.** If it is busy, raise `EmbeddingStoreBusyError` before touching any file.
3. **Clean up abandoned temporaries** under the lock (§5.6).
4. Run the existing header check, creation, inspection and recovery logic, unchanged.
5. Return a `NumpyEmbeddingStore` that **owns** the lock. `close()` and `__exit__` release it. If step 3 or 4 raises, release the lock before propagating.

**Invariant documented in the code.** The `_committed` cache, and the `index in committed` checks in `write_chunk` and `commit_chunk`, are valid *because* the handle holds the exclusive lock. This closes P4-A.

**Unique temporary names**
- `_atomic_write` and `_write_coords` use unique temporary names: `.<target>.<pid>.<16 hex>.tmp`, created with `O_CREAT | O_EXCL`.
- The final `os.replace` and the fsync order are unchanged. This closes P4-D.

**`_allocate` (creation, and `DISCARD_CORRUPT`)**
- Write the preallocated array to a unique temporary, `fsync` it, then `os.replace` it onto `embeddings.npy`, then `fsync` the directory.
- Never `open_memmap(mode="w+")` the live path. A reader that has the old inode mapped keeps valid memory, with no `SIGBUS`.
- The bytes are identical: a zero-filled `.npy` with the same header.

**Unchanged.** `finalize` is unchanged; it now runs under the lock.

**Read-only access.** `open_existing` takes **no lock** and creates nothing (§5.5).

**Docstring.** Replace "There is no lock: concurrent writers to one store are unsupported" with the enforced contract and the reader contract.

**Typed I/O.** Wrap every `OSError` in the write paths (creation, write, commit, finalize, discard) in `StorageIOError`. `FileNotFoundError` from external interference while the lock is held also maps to `StorageIOError`.

### 5.4 MIL checkpoints (`infrastructure/mil_artifacts.py`, `application/mil_training.py`, `ports`)

**Port.** `MILCheckpointStore` gains `claim(experiment_identity) -> ContextManager[None]`.

**`DirectoryCheckpointStore.claim(identity)`**
- Exclusive lock on `<checkpoint_root>/.locks/<identity>.lock`. If busy, raise `ExperimentBusyError`.
- Under the claim, clean up that identity's abandoned staging directories (§5.6).

**`MILTrainingService.train`**
- `with self._checkpoints.claim(experiment.identity):` wraps `find()`, the training loop and `save()`.
- A second worker gets `ExperimentBusyError` **before** `find()`. This closes P7-b, including the duplicate compute.
- A worker that comes after the first one finishes gets `reused=True`, as it does today.

**`save(descriptor, tensors)` is atomic**
1. It requires the claim for `descriptor.experiment_identity` to be held by the caller. If it is not held, `save` acquires it itself for the duration of the call.
2. If the target `<root>/<identity>/checkpoint.json` exists, keep the existing behaviour:
   - same digest: verify, and return;
   - different digest: `ExperimentConflictError`;
   - corrupt: `CheckpointIntegrityError`. Never delete, never replace.
3. If the target directory exists **without** `checkpoint.json` (a partial directory, for example one left by pre-Unit-001 code), it is **preserved as found** and `CheckpointIntegrityError` is raised. This happens already in `claim()`, before the lookup and before any training (review decision Q3). Nothing is moved, deleted, replaced or repaired; recovery requires explicit authorization. A directory holding unrelated files keeps raising `ExperimentConflictError`.
   - *Behaviour change:* the documented pre-SPEC-009 semantics "an interrupted write is overwritten" are withdrawn. One assertion of `test_interrupted_writes_are_not_checkpoints` changes from "the save replaces it" to "the save is refused, and the bytes are preserved". The change makes the check stricter.
4. Create `<root>/.staging/<identity>.<pid>.<token>/` (with `os.mkdir`, which fails if the directory exists). Write `weights.bin` and `checkpoint.json` there with the same bytes as today. `fsync` both files and the staging directory.
5. **Verify the staged copy**: reload it and re-hash the whole file and every tensor. On a mismatch, raise `CheckpointIntegrityError` and leave staging in place for the next claim to clean up.
6. `os.rename(staging, <root>/<identity>)`, then `fsync` `.staging/` and `<root>`.

**Result.** Readers (`find`, `load`, `evaluate`, `predict`) see either no checkpoint or a complete, verified one. P7-c becomes impossible: one consistent checkpoint, or a typed conflict.

**Readers** take no claim and create nothing.

### 5.5 Reader contract (embedding stores and checkpoints)

| # | Rule |
|---|---|
| R1 | Read-only access (`open_existing`, `NumpyBagSource`, `find`/`load` without a claim) takes no lock and creates no file or directory. It works on read-only and immutable (`chflags uchg`) trees |
| R2 | Only `FINALIZED` stores and published checkpoints are consumable. `NumpyBagSource.describe` already enforces this (unchanged) |
| R3 | `inspect()` on a store that is being written returns a snapshot. Every chunk it reports as committed hashes correctly at inspection time. It reports `FINALIZED` only once `manifest.json` exists and re-verifies. Chunks committed later are simply missing from the snapshot |
| R4 | While a writer follows the protocol, committed bytes never change. Writers write only uncommitted row ranges, and `DISCARD_CORRUPT` replaces files by rename (§5.3), so an existing mapping stays valid |
| R5 | A reader that opens a store during its creation gets `EmbeddingStoreIncompleteError` (the header is written last). It never gets a raw `OSError` and never a half-initialized store |
| R6 | A reader never reports whether a writer is alive. Liveness is known only to a writer that tries the lock (Q6) |
| R7 | A modification outside the protocol (external tampering) is detected at the next verification as `EmbeddingStoreCorruptError` / `CheckpointIntegrityError`, as today |

### 5.6 Cleanup of abandoned temporaries

**Store temporaries** are removed only while holding that store's lock, and only when they match exactly:

`^\.(header\.json|level0\.npy|embeddings\.npy|manifest\.json|\d{8}\.json)\.(\d+\.[0-9a-f]{16}\.)?tmp$`

- The pattern covers the store directory and `chunks/`, including the legacy fixed names written by pre-Unit-001 code.
- Every other file is untouched, dotfiles included.
- Each removal is recorded in the store handle's diagnostics.

**Checkpoint staging.** `.staging/<identity>.*` directories are removed only while holding the claim for that `<identity>`. Staging of other identities is untouched. Legacy fixed temporaries inside a partial target directory are handled together with Q3.

**Write-once document temporaries** have no lock domain, so they are **not** cleaned up automatically (Q4). They are dot-prefixed and unique, and are listed in the unit report.

**Never removed or replaced, by any cleanup:** lock files, `checkpoint.json`, `weights.bin` of a published checkpoint, `header.json`, `manifest.json`, chunk records, data files, and partial checkpoint directories (Q3).

### 5.7 Write-once documents (`write_once`, `_atomic_write` in `mil_artifacts`)

**Publication.** Write a unique temporary (`O_EXCL`), `fsync` it, then `os.link(tmp, path)`. That is an atomic create-if-absent; `EEXIST` means another writer won. Then unlink the temporary and `fsync` the directory.

**`EEXIST`.** Read the existing document:
- equal digest: success;
- different digest: `ExperimentConflictError`, as today.

**Bytes.** The published bytes are identical to today's. The SPEC-008 cohort manifest, inventory and pilot-selection writes reuse this path, and their existing tests (including the opt-in v1 rebuild) must stay green.

**`_atomic_write`.** Callers that intentionally replace a file (`cohort_sources` imports `_atomic_write`) keep replace semantics, but with unique temporary names.

### 5.8 Test infrastructure (start of G10)

**`pyproject.toml` markers:**
- `stress`: repeated multiprocess trials. The count comes from `PATHOLOGY_AI_STRESS_TRIALS`, default 20.
- `hardkill`: SIGKILL subprocess tests.
- `cuda`, `multi_gpu`: hardware.

**`tests/conftest.py`.** A collection hook turns `cuda` and `multi_gpu` skips into the reason `BLOCKED BY HARDWARE: <requirement>`.

**Existing CUDA test.** `test_cuda_inference_matches_cpu_within_tolerance` gets the `cuda` marker, with its assertion unchanged.

**Ordinary CI** runs everything. `stress` runs with the default trial count; the reviewer may ask for a larger count for the G9-STORAGE evidence.

## 6. Planned regression tests

Each test names the readiness probe it promotes, where there is one. The deterministic interleavings use threads with `threading.Event` gates, installed by `monkeypatch` on private functions. Production code gets no test hooks.

### 6.1 `tests/contract/test_storage_locking.py`

| ID | Test | Probe |
|---|---|---|
| L1 | A second writable `open` of the same store in the same process raises `EmbeddingStoreBusyError`. The directory listing and every file hash are unchanged | P4-A |
| L2 | A second `open` from another process, while the first holds the store, raises `EmbeddingStoreBusyError` | P4-A |
| L3 | Creation race: B enters `open` while A is creating. B is busy, and A's committed chunk 0 still verifies | P4-C |
| L4 | Write/commit interleave across two handles is impossible: the second handle is busy | P4-B |
| L5 | The lock is released by `close()`, by an exception inside `with`, and by garbage collection; `close()` is idempotent; re-acquiring after release succeeds | — |
| L6 | The lock file persists: same inode across 100 acquire/release cycles. With `os.unlink`, `os.remove` and `os.rename` monkeypatched to record calls, no call targets `.locks/` | — |
| L7 | The lock file is replaced externally between `open` and `flock` (simulated): `StorageLockError`, and nothing is touched | — |
| L8 | `flock` raising `ENOLCK` or `EOPNOTSUPP` (monkeypatched): `StorageLockError` with the local-filesystem message | — |
| L9 | Lock used after fork: in a forked child, a store operation raises `StorageLockError` | — |
| L10 | Temporary names are unique and created with `O_EXCL`: a pre-existing foreign temporary with the legacy fixed name is not truncated before cleanup, and a concurrent unique temporary is never opened by another writer | P4-D |
| L11 | Cleanup removes only pattern-matching temporaries, including the legacy names. Non-matching dotfiles and all artifact files are untouched. Read-only `open_existing` removes nothing | — |
| L12 | `open_existing` and `NumpyBagSource` create no file or directory: the root listing is identical, and it works on a `chmod a-w` root | R1 |
| L13 | A reader during creation gets `EmbeddingStoreIncompleteError`, never `OSError` | R5 |
| L14 | A reader thread polls `inspect()` while a writer commits 22 chunks: every reported committed chunk verifies, `FINALIZED` never appears before `manifest.json` exists, and no untyped exception occurs | R3 |
| L15 | `DISCARD_CORRUPT` with a reader that has the data file memory-mapped (in a subprocess, to contain a crash): the reader keeps reading its old bytes without `SIGBUS`, and the writer's new file verifies after the recompute | R4 |
| L16 | Injected `ENOSPC`, `EIO` and `EROFS` (monkeypatched `os.write` / `os.replace`) raise `StorageIOError`, which is both an `OSError` and a `DomainError` and carries `errno`. No chunk is committed on failure | — |

### 6.2 `tests/contract/test_checkpoint_publication.py`

| ID | Test | Probe |
|---|---|---|
| C1 | Racing saves with different results (A.weights → B.weights → B.descriptor → A.descriptor, forced via gates): the final state is one consistent checkpoint, or the second writer gets `ExperimentBusyError` / `ExperimentConflictError`. **Never** `CheckpointIntegrityError` | P7-c |
| C2 | A second claim on the same identity, in the same process or in another one, raises `ExperimentBusyError` before `find()` is called (`find` is monkeypatched to record calls) | P7-b |
| C3 | Corruption injected into the staged copy is never published: `CheckpointIntegrityError`, the target is absent, and staging is left for cleanup | — |
| C4 | Staging cleanup removes only `.staging/<identity>.*` directories, and only under that identity's claim. Other identities' staging is untouched | — |
| C5 | An existing corrupt *complete* checkpoint is never deleted or replaced: `train` raises `CheckpointIntegrityError`, and the directory bytes are unchanged | — |
| C6 | A legacy partial directory (`weights.bin` only, plus legacy temporary names) is preserved byte for byte. `claim` and `save` raise `CheckpointIntegrityError`, and nothing else appears at the root (Q3) | — |
| C7 | `write_once` race: two identical writers both succeed with one file; two different writers give exactly one winner and one `ExperimentConflictError`; never a torn document | — |
| C8 | Readers (`find`, `load`, `evaluate`) during a publish see either `None` / `CheckpointMissingError` or the complete checkpoint, never a partial one | R2 |

### 6.3 `tests/integration/test_storage_stress.py` (marker `stress`)

| ID | Test | Probe |
|---|---|---|
| S1 | 2, 4 and 8 spawned processes open the same store and write every chunk, repeated N times. Each trial ends with one writer having completed and every other writer having received `EmbeddingStoreBusyError` (or reused the finalized store, if it opened after release). Zero untyped exceptions; the final store verifies; the content digest equals the golden | P4-D |
| S2 | 2 and 4 processes train the same experiment, repeated N times (small synthetic cohort, few epochs). Exactly one trains; the others are `ExperimentBusyError` or `reused=True`. The checkpoint verifies. Zero untyped exceptions | P7-b |
| S3 | 4 processes over 6 synthetic slides with overlapping assignment, each retrying busy slides. Every slide is finalized exactly once, with digests equal to a sequential run | P5 |

### 6.4 `tests/integration/test_hard_kill_recovery.py` (marker `hardkill`)

| ID | Test | Probe |
|---|---|---|
| K1 | SIGKILL of the store holder after 3, 7 and 11 of 22 chunks: the lock is immediately acquirable; the resume's reads equal the missing patches; the result equals the clean-run golden; no temporaries remain after the resume | P6 |
| K2 | SIGKILL between `write_chunk` and `commit_chunk` (a gate on commit): the uncommitted chunk is recomputed, and the result is identical | — |
| K3 | SIGKILL during the finalize temporary write: the resume finalizes without reads, and the result is identical | — |
| K4 | SIGKILL of the trainer while it holds the claim (mid-epoch, and during staging): the claim is released, no checkpoint is visible, the next claim cleans the staging, and the rerun publishes bit-identical weights (CPU) | — |
| K5 | A second process waiting on a busy store (retry loop in the test) acquires the lock within 1 s after the holder is killed | — |

### 6.5 `tests/integration/test_storage_format_preservation.py`

| ID | Test |
|---|---|
| F1 | Every value in `goldens-v1.json` (Step 0) is reproduced exactly |
| F2 | The SPEC-008 cohort manifest v1, the inventory and the pilot-selection documents are byte-identical to their pinned SHA-256 values (the existing pins), when they are rebuilt through the new `write_once` |
| F3 | A finalized store and a published checkpoint contain exactly the v1 file set. `.locks/`, `.staging/` and `.abandoned/` live only at the roots, never inside artifact directories |

### 6.6 Opt-in, read-only: `tests/integration/test_smoke_e2e_artifacts.py`

When `PATHOLOGY_AI_SMOKE_E2E_ROOT` is set:
- every store under `stores/` verifies as `FINALIZED`;
- both checkpoints load and verify, with equal checkpoint ids;
- every file's SHA-256 equals a listing captured in Step 0;
- the recursive listing of the root is identical before and after the test, so nothing is created, `.locks/` included.

When the variable is unset, the test is skipped with a reason.

## 7. Out of scope for this unit

- Identity, profile or `exact@2` changes (Unit 002).
- Numerical flags or RNG isolation (Unit 003).
- Any launcher or scheduler (Unit 004).
- Blocking or timed lock waits (unless Q2 decides otherwise).
- Liveness probes for readers (Q6).
- Network filesystems.

## 8. Verification commands

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest -q -rs                                   # default environment
PATHOLOGY_AI_SURGEN_UPSTREAM=~/projects/SurGen-Dataset PATHOLOGY_AI_SURGEN_LEGACY=../digital-pathology \
  uv run pytest -q -rs                                 # expect 720 + new passed, 52 skipped
PATHOLOGY_AI_STRESS_TRIALS=100 uv run pytest -q -m stress
uv run pytest -q -m hardkill
PATHOLOGY_AI_SMOKE_E2E_ROOT=~/pathology-ai-data/smoke_e2e/smoke-20261111T130922Z \
  uv run pytest -q tests/integration/test_smoke_e2e_artifacts.py   # opt-in, read-only
```

Run on AC power under `caffeinate -i`; earlier stalls are consistent with the host sleeping.

## 9. Acceptance criteria (G9-STORAGE)

| # | Criterion |
|---|---|
| A1 | Every test in §6.1–§6.5 passes on macOS (APFS). Every promoted probe (P4-A/B/C/D, P6, P7-b/c) passes |
| A2 | `stress` at 100 trials: zero untyped exceptions, zero corrupt or missing stores or checkpoints |
| A3 | `hardkill`: every resume is identical to the clean-run golden, and no lock stays held after SIGKILL |
| A4 | Full suite: the previous 719/53 (default) and 720/52 (SurGen roots) plus the new tests, with zero failures. `ruff` and `mypy --strict` are clean |
| A5 | F1–F3 pass: no format, byte or digest change |
| A6 | The smoke E2E opt-in check passes and creates nothing. This is run by the owner, or reported as not run, with the reason |
| A7 | No new dependency; `tests/architecture/test_dependency_rules.py` passes |
| A8 | No code path deletes or replaces a lock file, a complete artifact or a corrupt artifact (L6, C5, plus a review of every `unlink`, `rmtree` and `replace` call, listed in the report) |
| A9 | Report `.claude/reports/009-001-storage-and-concurrency-safety.md` containing: the environment, the test counts per environment, the matrix rows 4.x, 6.x and 7.x updated to PASS/FAIL, the golden comparison, the smoke check result, the list of every changed file, and any deviation from this task |

## 10. Expected changes (for review sizing)

| File | Change |
|---|---|
| `infrastructure/locking.py` | New |
| `infrastructure/embedding_store.py` | Lock in `open`, unique temporaries, replace-based `_allocate`, cleanup, typed I/O, docstring |
| `infrastructure/mil_artifacts.py` | `claim`, staged publication, `link`-based `write_once`, unique temporaries, typed I/O |
| `application/mil_training.py` | `train` under the claim |
| `ports/__init__.py` | `MILCheckpointStore.claim` |
| `domain/errors.py` | 4 new error classes |
| `pyproject.toml`, `tests/conftest.py` | Markers and the hardware skip reason |
| `tests/…` | New test files from §6, plus `tests/fixtures/spec009/goldens-v1.json` |

Anything beyond this list is a deviation and must be justified in the report.

## 11. Stop condition

Stop after the report. Wait for G9-STORAGE. Do not start Unit 002.

## 12. Questions put to the architecture reviewer (all resolved on 2026-11-29; see SPEC-009 §17)

The tables keep the questions as asked. **The decisions in SPEC-009 §17 supersede the "proposed default" column.** In particular:
- Q3 is now *preserve and refuse*, not *quarantine*.
- Q9 now *also binds the driver version*.
- Q11 is deferred to the Unit 002 review.

### Unit 001 (must be answered or deferred before it starts)

| # | Question | Proposed default |
|---|---|---|
| Q1 | ADR naming: the convention is one ADR per SPEC. The three ADRs are filed as `009A` / `009B` / `009C`, following the `008B` prompt precedent. Accept? | Accept |
| Q2 | Lock wait policy: fail immediately when busy, or offer an optional bounded wait (`lock_timeout_s`)? | Non-blocking only in Unit 001. Retrying belongs to the orchestrator (Unit 004) |
| Q3 | A legacy partial checkpoint directory (no `checkpoint.json`): (a) quarantine by rename to `.abandoned/`, or (b) typed refusal that needs operator action? Today the documented behaviour is to overwrite it | (a): no deletion, recovery stays automatic, evidence is kept |
| Q4 | Write-once document temporaries left by a crash have no lock domain. Is "no automatic cleanup, listed in the report" acceptable? | Yes |
| Q5 | Reusing an already finalized store still takes the writer lock, so two concurrent reuses make one of them busy. Accept, or add a lock-free fast path for finalized stores? That path would contradict "lock before checking" | Accept the busy result; Unit 004 treats it as a skip and retry |
| Q6 | Readers do not report writer liveness (R6). Is a diagnostic `lock_status()` (which would briefly take the lock) wanted? | No; it would create spurious busy results for writers |
| Q7 | The C2 binding does not pin `infrastructure/` code. After Unit 001 merges, should a C2 resume run on `73fd6fc` (a pinned worktree) or on the new code (formats identical, F1–F3)? | An owner decision, recorded in the cohort ledger before any C2 resume |
| Q8 | Must Unit 001 be verified on Linux (ext4) before G9-STORAGE, or is Linux deferred to Unit 005? No Linux host is available here | Defer to Unit 005; macOS evidence for G9-STORAGE |

### Later units (no blocker for Unit 001)

| # | Question | Proposed default |
|---|---|---|
| Q9 | Unit 002: is the NVIDIA driver version compatibility-affecting or provenance only? | Provenance only: kernels come from the CUDA runtime and cuDNN that torch ships with |
| Q10 | Unit 002: should GPU compatibility bind the exact product name or only the compute capability? cuBLAS heuristics depend on SM count, so the same capability does not guarantee the same kernels | Exact product name |
| Q11 | Unit 002: CPU and MPS profiles. Bind the macOS major version for MPS? Bind the CPU thread count, on which CPU MIL bit-identity depends? | macOS major: yes. Thread count: provenance plus a recorded limitation |
| Q12 | Unit 003: deterministic algorithms for UNI *extraction* as well (performance cost unknown on CUDA), or for MIL only? | Both, as ADR-009B D3 states; revisit with Unit 005 measurements |
| Q13 | Unit 003: the new `fp32_precision` API is used exclusively. Third-party code using the legacy setters is detected at batch boundaries and fails the run. Accept failing closed over silently re-applying the flags? | Fail closed |
| Q14 | Unit 005: which Linux host? It needs at least two identical NVIDIA GPUs (Ampere or newer, so that TF32 is meaningful) and ideally one GPU of a different model. Which CUDA and driver versions? Who authorizes access? | Owner to provide |

## 13. Review conditions incorporated (2026-11-29)

| Condition | Where it is met |
|---|---|
| Locks acquired before checking or creating protected artifacts | §5.1, §5.3 (`open`), §5.4 (`claim` before `find`) |
| Lock files never truncated, unlinked or replaced; inode consistency validated | §5.1 steps 2, 4, 5 and 9 |
| Forked children cannot own, prolong or release a parent's lock; inherited descriptors and termination tested explicitly | §5.1 step 6; fork tests in `tests/contract/test_storage_locking.py` |
| Release on normal completion and on exceptions; SIGKILL recovery verified | §5.1 steps 7 and 8; `tests/integration/test_hard_kill_recovery.py` |
| Supported process-start methods documented | `infrastructure/locking.py` docstring |
| Private staging; staged contents verified before publication; no replacement of a committed artifact | §5.4 |
| File and directory fsync order; atomic visibility distinguished from crash durability | `infrastructure/durable.py` and `infrastructure/mil_artifacts.py` docstrings; SPEC-009 §7 |
| Corrupt or partial artifacts preserved; integrity failures never silently repaired | §5.4 step 3 (Q3), §5.6 |
| Readers read-only; never accept inconsistent data and metadata; recovery never truncates mapped files; readers tested concurrently with publication and recovery | §5.5; reader tests |
| v1 digests, schemas and formats preserved; goldens captured before implementation; smoke E2E verified read-only; SPEC-008 documents and C2 binding byte-identical | §4, §6.5, §6.6; report 009-001 |
