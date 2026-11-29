# Report: SPEC-009 Unit 001 — Storage and Concurrency Safety

**Date:** 2026-11-29
**Authorization:** G9-ARCHITECTURE, approved with conditions (2026-11-29). Unit 001 only.
**Task:** `.claude/prompts/009-001-storage-and-concurrency-safety.md` (TASK-009-001)
**Baseline:** `main` at `73fd6fc8dca910257705bb7bedc25c29060f647e`. All changes are uncommitted.
**Scope:** G1 (embedding-store writer exclusion), G2 (unique temporary names, typed I/O errors), G5 (experiment claims, atomic checkpoint publication), start of G10 (test markers).
**Outcome:** **Implemented and verified on macOS (APFS).**
- Every promoted readiness probe now passes.
- No untyped exception occurred in 600 stress trials (2,700 worker processes).
- SIGKILL recovery reproduces the uninterrupted golden result. This is evidence of recovery from a **process crash**. It is **not** proof of durability under power loss, which was not tested (§5).
- Every v1 golden digest is reproduced byte for byte.
- Linux and NVIDIA behaviour remain **UNVERIFIED** (review decisions Q8 and Q14).

**G9-STORAGE: APPROVED WITH CONDITIONS** by the architecture reviewer on 2026-11-29, for the validated macOS / local POSIX environment. The conditions are in §13. Linux certification and real NVIDIA validation remain pending.

---

## 1. Environment

| Item | Value |
|---|---|
| Host | Apple M4 Pro, 12 CPU cores, 24 GiB, macOS 27.2.1, APFS (local), AC power, runs under `caffeinate -dimsu` |
| Software | Python 3.12.13, torch 2.14.1 (no CUDA), numpy 2.5.4; uv-managed `.venv` |
| Devices | CPU and MPS. **No CUDA, no Linux host**: everything that depends on them is unverified |
| Constraints kept | No WSI download, no real extraction or training, synthetic fixtures only. C2 paused, Phase D not started, nothing committed or pushed |

**Earlier runs were slow.** Several test runs took far longer in wall time than pytest reported, for example 10–16 minutes of wall time for 103 s of measured time. This is consistent with the host being suspended. Every run quoted below used `caffeinate -dimsu`.

## 2. Files changed

### Production code

| File | Change |
|---|---|
| `infrastructure/locking.py` | **New.** `ExclusiveFileLock`: persistent lock files, fail-fast `flock`, inode validation, in-process registry, fork handling (§4) |
| `infrastructure/durable.py` | **New.** `full_fsync`, unique `temporary_for`, `O_EXCL` `new_file`, `replace_atomically`, `publish_new` (`link`, never replace), `storage_io` (OSError → `StorageIOError`), `abandoned_temporaries` (report only) |
| `infrastructure/embedding_store.py` | The writer lock is taken in `open` before any check, and released by `close()`. Abandoned temporaries are cleaned up under the lock. `_allocate` and `_write_coords` build privately and rename. Write paths raise typed I/O errors. `finalized_manifest()` returns only the body cross-checked by the same inspection. Fork-guarded writes. Docstring states the enforced contract and the reader contract. The historical helper names `_full_fsync`, `_fsync_path` and `_atomic_write` are kept as aliases |
| `infrastructure/mil_artifacts.py` | `DirectoryCheckpointStore.claim()`; staged, verified, rename-published `save()`; partial or corrupt targets are preserved and refused (Q3); staging cleanup scoped to the claimed identity; `write_once` publishes with `link`; unique temporaries; typed I/O |
| `application/mil_training.py` | `train()` holds the experiment claim from before the checkpoint lookup through publication (`_train_claimed`) |
| `ports/__init__.py` | `MILCheckpointStore.claim(experiment_identity)` |
| `domain/errors.py` | `EmbeddingStoreBusyError` (`EMBEDDING_STORE_BUSY`), `ExperimentBusyError` (`EXPERIMENT_BUSY`), `StorageLockError` (`STORAGE_LOCK`), `StorageIOError` (`STORAGE_IO`; also an `OSError`, keeps `errno`) |
| `pyproject.toml` | Markers `stress`, `hardkill`, `cuda`, `multi_gpu` |

### Tests

| File | Change |
|---|---|
| `tests/conftest.py` | Hook: tests marked `cuda` or `multi_gpu` are skipped with `BLOCKED BY HARDWARE: …` when the hardware is absent |
| `tests/unit/test_torch_encoders.py` | `@pytest.mark.cuda` added to `test_cuda_inference_matches_cpu_within_tolerance`; the assertion is unchanged |
| `tests/contract/test_mil_checkpoints.py` | **One assertion changed, by review decision Q3** (§9) |
| `tests/storage_goldens.py`, `tests/fixtures/spec009/goldens-v1.json` | **New.** Golden capture, run at baseline before any change (§7) |
| `tests/storage_support.py` | **New.** Subprocess lock `Holder`, tree hashing |
| `tests/contract/test_storage_locking.py` | **New**, 24 tests |
| `tests/contract/test_checkpoint_publication.py` | **New**, 14 tests |
| `tests/integration/test_storage_stress.py` | **New**, 6 tests, marker `stress` |
| `tests/integration/test_hard_kill_recovery.py` | **New**, 7 tests, marker `hardkill` |
| `tests/integration/test_storage_format_preservation.py` | **New**, 3 tests |
| `tests/integration/test_smoke_e2e_artifacts.py` | **New**, 1 opt-in, read-only test |

### Architecture documents

The review decisions are incorporated in:
- `.claude/specs/009-multi-gpu-execution-architecture.md`: status, §7, §12, §14, §17;
- ADR-009A (D8: Q9–Q11), ADR-009B (D8a: Q12–Q13), ADR-009C (Q7, D5a: Q3);
- TASK-009-001: status, §5.1, §5.4, §5.6, §12, and the new §13.

### Not changed

Every file listed in `c2-binding.json`, `cohort_sources.py`, `wsi_inventory.py` and every pipeline YAML are unchanged.

## 3. Implementation decisions

| # | Decision | Reason |
|---|---|---|
| I1 | The lock lives at `<root>/.locks/<id>.lock`, beside the artifact, never inside it | v1 artifact directories are never written into (ADR-009C D1) |
| I2 | `flock`, not POSIX `fcntl` record locks | Record locks are released when *any* descriptor of the file closes in the process. `flock` belongs to the open file description, and conflicts between descriptors in one process were verified on this host |
| I3 | An in-process registry keyed by `(st_dev, st_ino)` | Fails fast for a second holder in the same process, without depending on `flock` behaviour between threads |
| I4 | The lock is not reentrant; a store handle owns exactly one | Keeps ownership explicit. `save()` reuses a claim only through the same store object's claim table |
| I5 | No holder record in the lock file | The review forbids truncating lock files. Busy errors name the artifact only |
| I6 | `_allocate` and `_write_coords` build a private temporary and rename it | Recovery must never truncate a file a reader may have mapped. The bytes are unchanged (golden-verified) |
| I7 | A checkpoint target without `checkpoint.json` raises `CheckpointIntegrityError` already in `claim()` | Q3, and no compute is wasted before the refusal. A directory with unrelated files still raises `ExperimentConflictError` |
| I8 | `write_once` publishes with `os.link` | Atomic create-if-absent on local POSIX filesystems; no replacement is possible |
| I9 | `StorageIOError` subclasses both `DomainError` and `OSError` | Typed, with a stable code, and compatible with existing `except OSError` callers |
| I10 | `finalized_manifest()` returns the body held from the same inspection | Closes a time-of-check/time-of-use gap found during the work: before, the manifest was re-read after verification without being cross-checked |

## 4. Lock lifecycle and ownership model

| Phase | Behaviour |
|---|---|
| Acquire | 1. `mkdir -p .locks`, synced if newly created.<br>2. `open(O_RDWR \| O_CREAT \| O_EXCL \| O_CLOEXEC \| O_NOFOLLOW)`, falling back to opening the existing file. Never `O_TRUNC`.<br>3. Registry check, then `flock(LOCK_EX \| LOCK_NB)`.<br>4. `fstat(fd)` must equal `stat(path, follow_symlinks=False)` and be a regular file.<br>Always taken *before* the protected artifact is checked or created |
| Contention | Raised immediately: `EmbeddingStoreBusyError` or `ExperimentBusyError`. No retry (Q2) |
| Untrustworthy lock | Replaced or removed lock file, symlink, or a filesystem without `flock` (`ENOLCK`, `EOPNOTSUPP`, `EINVAL`): `StorageLockError`, nothing touched |
| Hold | Store: from `open()` until `close()`. Claim: the `with` block, covering lookup, training and publication |
| Release | `close()`, `__exit__` and exception paths: `LOCK_UN`, then `close`; idempotent. A forgotten handle is released when it is garbage-collected (`weakref.finalize`) |
| SIGKILL / crash | The kernel closes the descriptor and releases the lock. Verified: a waiting writer acquires within 1 s |
| Lock file | Persistent. Never truncated, written, unlinked, renamed or replaced (audit in §10, A8) |
| `spawn`, `forkserver`, `exec` | Supported. The descriptor is non-inheritable with `FD_CLOEXEC` (tested) |
| `fork` | An `os.register_at_fork` child hook closes inherited lock descriptors without `LOCK_UN`, and detaches inherited finalizers. Tested: the child cannot write (`StorageLockError`); the child's `close()` does not release the parent's lock; a still-running forked child (via `os.fork` and via `multiprocessing` "fork") does not prolong a lock the parent released |

## 5. Publication and durability guarantees

**Atomic visibility versus crash durability.** Atomic visibility means a reader sees the old state or the complete new state. Crash durability means the new state survives power loss once the call returns. They are obtained separately, by the step order below. On macOS each sync is `F_FULLFSYNC`.

**Evidence boundary (review condition).**
- Atomic visibility and recovery from a *process* crash are **tested**: concurrent readers, staged-publication fault injection, and SIGKILL at four points.
- Durability under *power loss* or a kernel crash is a **design property only**. It follows from the sync order below and from the filesystem's guarantees, and it was **not tested**. The SIGKILL evidence must not be presented as proof of it.

| Artifact | Order |
|---|---|
| Chunk record, header, manifest | 1. Write a unique `O_EXCL` temporary.<br>2. Sync the file.<br>3. `rename` it onto the target: **visible**.<br>4. Sync the directory: **durable**.<br>Data rows are synced before their record is written (unchanged). Runs under the store lock |
| Data and coordinate files | Build a private temporary, sync it, then `rename`. Never truncated in place |
| Checkpoint | Under the claim:<br>1. Write `weights.bin` and `checkpoint.json` into `.staging/<id>.<pid>.<token>/`.<br>2. Sync both files and the staging directory.<br>3. **Re-read and verify the staged copy**: descriptor digest, whole-file SHA-256, per-tensor SHA-256.<br>4. Check the target is absent.<br>5. `rename(stage, <root>/<id>)`: **visible**.<br>6. Sync `.staging/` and `<root>`: **durable** |
| Write-once document | Unique temporary, synced → `link(tmp, path)`: create if absent, **never replace** → unlink the temporary → sync the directory. On `EEXIST`, an identical document is accepted; a different one raises `ExperimentConflictError` |

**What is never replaced.** An existing committed checkpoint, document or chunk record is never replaced.

**Existing partial or corrupt artifacts (Q3).** They are preserved byte for byte and refused with a typed integrity error. Nothing is moved, deleted or repaired. The explicit `DISCARD_CORRUPT` policy of embedding stores is unchanged; it is an explicit authorization given per run.

**Crash cases**
- A crash before the rename leaves only private staging or temporaries. The next holder of the matching lock removes them, and only those that match the exact patterns.
- Document temporaries are only *reported* (Q4).

## 6. Reader consistency guarantees

| Guarantee | Evidence |
|---|---|
| Read-only access takes no lock and creates nothing, and works on a fully read-only tree (`chmod a-w`) without `.locks/` | `test_read_only_access_creates_nothing…`; smoke check (tree unchanged) |
| Only `FINALIZED` stores and published checkpoints are consumable. The manifest body returned is the one cross-checked in the same inspection against the data, coordinates, every chunk record and the header | `test_a_manifest_appearing_during_verification_is_never_returned_unchecked` |
| A reader during creation gets `EmbeddingStoreIncompleteError`, never a raw `OSError` | `test_a_reader_during_creation…` |
| Concurrent readers see only verified, monotonically growing snapshots, never a corrupt or premature `FINALIZED` | `test_concurrent_reader_sees_only_verified_snapshots` (3/3 repeats) |
| Recovery never truncates a mapped file. A reader in another process keeps reading its mapping (no `SIGBUS`) while `DISCARD_CORRUPT` replaces the data file | `test_recovery_never_truncates_a_file_a_reader_has_mapped` |
| Checkpoint readers during publication see nothing (`None` / `CheckpointMissingError`), then the complete checkpoint | `test_readers_during_publication_see_nothing_or_everything` |
| Readers do not monitor liveness (Q6) | By design |

## 7. Golden digests, before and after

The goldens were captured with `python -m tests.storage_goldens` at `73fd6fc` **before any production change**. The capture was run twice and gave byte-identical results. They are stored in `tests/fixtures/spec009/goldens-v1.json` (SHA-256 `4bf0b709…85f1da`). After the change, `test_every_baseline_golden_is_reproduced` recomputes them, and every value matches.

| Artifact | Value (before = after) |
|---|---|
| Contract store id | `pai-emb-3971566ee2886a84e72f796d5f9490c6`; equal |
| Pipeline store (169 patches, batches of 8) | `pai-emb-3987f7e472373cd25bbedff98a60c04f`; run identity, content digest, manifest digest and 26 file SHA-256 values; equal |
| MIL experiment identity | `pai-milexp-b2273ef32c2b8b66e6e1df629679f481` |
| Checkpoint id | `pai-milckpt-882092c82412589be7f20d83c40f62f2` |
| `weights.bin` SHA-256 | `d2ea0a528ac1e056…2982434` |
| Dataset / split / predictions digests | `62529df1…f414` / `301d403b…3328` / `f2bd7087…7642` |
| SPEC-008 cohort manifest, split, reconciliation, rewritten via `write_once` | byte-identical to the pins (`f7748332…`, `48105e86…`, `69c3728c…`) |
| WSI inventory and pilot selection, rewritten | byte-identical to the pins (`4d8b53a5…`, `bc320a1b…`) |
| Artifact file sets | stores: `header.json`, `embeddings.npy`, `level0.npy`, `manifest.json`, `chunks/*`; checkpoints: `weights.bin`, `checkpoint.json`. No lock, staging or temporary inside them |

## 8. Regression-test results

| Check | Result |
|---|---|
| `ruff check .`, `ruff format --check .` | Pass (234 files) |
| `mypy` (strict, project configuration, 163 files) | Pass |
| Full suite, default environment | **773 passed, 54 skipped**, 0 failed (203 s). Baseline 719 / 53; +54 new tests; +1 skip = the opt-in smoke test |
| Full suite, SurGen source roots set | **774 passed, 53 skipped**, 0 failed (204 s). Baseline 720 / 52 |
| New locking contract tests | 24/24, repeated 3× |
| New checkpoint-publication tests | 14/14, repeated 3× |
| Existing embedding-store and checkpoint contract tests | all pass (inside the full suites), with the one Q3 assertion change |
| `-m stress`, `PATHOLOGY_AI_STRESS_TRIALS=100` | **6/6 pass** in 11 min 18 s. Stores: 300 trials × {2, 4, 8} writers (1,400 workers). Training: 200 trials × {2, 3} trainers (500 workers). Documents: 100 trials × 8 writers (800 workers). Zero untyped exceptions, zero corrupt or missing artifacts, exactly one creator or trainer per trial, and bit-identical weights across all trials |
| `-m hardkill` | 7/7, repeated 4× (once in each full suite, plus 3 more runs) |
| Format preservation (goldens, SPEC-008 pins, file sets) | 3/3 |
| Smoke E2E artifacts, read-only (`PATHOLOGY_AI_SMOKE_E2E_ROOT`, plus the listing captured before the change) | **Pass.** 5 stores finalized; both checkpoints load with equal ids; the MIL documents re-read. External check: the 200 file SHA-256 values and the 220-entry tree are identical before and after the whole unit, and no `.locks/` was created |
| C2 binding: `c2_preflight.py --print-binding` before and after | Both byte-identical to `c2-binding.json`, SHA-256 `14fd2818…3039`. Every bound file re-hashes to its pin |
| CUDA test | `SKIPPED: BLOCKED BY HARDWARE: needs an NVIDIA CUDA device (0 available)` |

### Readiness matrix, updated rows (from report 009 §3)

| ID | Before | After | Test |
|---|---|---|---|
| 4.3 Committed chunk rewritten by a second handle (P4-A) | FAIL | **PASS** | `test_second_writer_in_process_is_busy…`, `…in_another_process…` |
| 4.4 Creation race (P4-C) | FAIL | **PASS** | `test_creation_race_never_reallocates…` |
| 4.5 Uncontrolled race and fixed temporary names (P4-D) | FAIL | **PASS** | `test_concurrent_writers_on_one_store` (100 trials × 2/4/8) |
| 4.2 Write/commit interleave (P4-B) | PASS (detected) | **PASS** (now impossible) | `test_write_commit_interleave…` |
| 6.2 SIGKILL resume (P6) | PASS | **PASS** | `test_sigkill_*` |
| 6.3 Interrupted vs live writer | NOT IMPLEMENTED | **PASS** (the lock is the liveness signal for writers; readers do not monitor it, Q6) | `test_a_waiting_writer_acquires_promptly_after_sigkill` |
| 7.2 Duplicate concurrent training (P7-b) | FAIL | **PASS** | `test_duplicate_training_runs_once`, `test_concurrent_duplicate_trainings` |
| 7.3 Racing saves with different results (P7-c) | FAIL | **PASS** | `test_racing_saves_end_in_one_consistent_checkpoint` |
| 7.4 Same experiment on two GPUs recognised as a duplicate | FAIL | **FAIL** (unchanged: identity, Unit 002) | — |
| 1.x, 2.x, 3.x, 5.3, 6.4 | — | unchanged (Units 002–005); CUDA items BLOCKED BY HARDWARE | — |

## 9. Deviation from "do not weaken existing assertions"

`tests/contract/test_mil_checkpoints.py::test_interrupted_writes_are_not_checkpoints` used to assert that `save()` *replaces* a partial checkpoint directory. Review decision Q3 reverses that behaviour. The assertion now requires:
- `CheckpointIntegrityError`;
- the partial directory still holding exactly `weights.bin`, with the bytes `b"partial"`.

That is stricter than before, not weaker. All other assertions of that test, `find() is None`, `load()` raising `CheckpointMissingError`, and unrelated files raising `ExperimentConflictError`, are unchanged. No other existing assertion was modified.

## 10. Acceptance criteria (TASK-009-001 §9)

| # | Criterion | Status |
|---|---|---|
| A1 | All §6 tests pass on macOS; every promoted probe passes | **Met** |
| A2 | `stress` at 100 trials: zero untyped exceptions, zero corrupt or missing artifacts | **Met** (§8) |
| A3 | `hardkill`: resumes identical to the golden; no lock held after SIGKILL | **Met** |
| A4 | Full suites, ruff and mypy green | **Met**: 773/54 and 774/53, 0 failures |
| A5 | No format, byte or digest change | **Met** (§7) |
| A6 | Smoke E2E check passes and creates nothing | **Met** (run by Claude with the before-listing; the owner may re-run it) |
| A7 | No new dependency; architecture rules pass | **Met** (standard library only; `test_dependency_rules` is in the green suite) |
| A8 | No code path deletes or replaces a lock file, a complete artifact or a corrupt one | **Met.** Audit of every `unlink`, `rmtree`, `replace` and `rename` call: own temporaries only (`durable.py:94,106`); replace of a private temporary onto its target, under the store lock (`durable.py:114`, `embedding_store.py:723,745`); staging of the claimed identity only (`mil_artifacts.py:231`); staging renamed onto an *absent* target (`mil_artifacts.py:364`); abandoned store temporaries under the lock (`embedding_store.py:768`); the explicit `DISCARD_CORRUPT` path, which is unchanged (`embedding_store.py:667–675`). Plus the runtime spy test on lock files |
| A9 | This report | **Met** |

## 11. Remaining limitations and risks

1. **Linux is unverified (Q8).** All evidence is from macOS on APFS. `flock`, `link`, `rename` and fsync semantics on ext4 and xfs are expected to hold, but they are certified only in Unit 005.
2. **Writers from before Unit 001 are not excluded.** Code at `73fd6fc` takes no lock. Running old and new code against the same root at the same time is unsafe. This is relevant to any C2 resume (Q7: bind the code revision first).
3. **Disk full during a memory-mapped row write: operational risk R-1.** Writing rows into the sparse, memory-mapped data file on a full disk can raise `SIGBUS` instead of a typed error. This behaviour predates Unit 001 and is not changed. A crash of this kind is recoverable by resume. Mitigation: the disk-capacity preflight and monitoring required in Unit 004 (SPEC-009 §10).
4. **`cohort_sources._write_bytes_once`: technical debt TD-1.** It writes the SPEC-008 split and reconciliation CSVs by checking and then replacing. It now uses unique temporaries, so writers cannot crash each other, but two concurrent writers with *different* bytes could both appear to succeed. **SPEC-008 is not modified** (review condition). The race is tracked as debt only. These files are written by owner-run cohort builds, never by concurrent workers.
5. **Lock files accumulate.** There is one 0-byte file per store or experiment ever written. Permanent lock files are **accepted** (review condition), and no automatic deletion will be implemented. Manual deletion is **not** a supported procedure: a holder that already has the lock would not notice its file being replaced. If it is ever done, it must be done with no process using the root.
6. **Reusing a finalized store needs the writer lock**, so concurrent reuses get BUSY (Q5, accepted). Orchestration (Unit 004) must treat BUSY as "skip and retry".
7. **Forks from C extensions.** The fork hook covers Python-level `os.fork` and `multiprocessing` "fork". A C extension that forks without Python's at-fork hooks would bypass it; `exec`-based children are unaffected.
8. **Leaked handles.** A writable handle that is never closed holds its lock until it is garbage-collected or the process exits.
9. **More fsync calls.** Lock directory creation, the staging directory and the staging root each add a sync. The full suite went from 154 s to 203 s, mostly because of the 54 new tests.
10. **Lock-free readers.** They rely on the protocol. Writes outside the protocol, such as external tampering, are detected only at the next verification.

## 12. Recommended G9-STORAGE decision

**APPROVE WITH CONDITIONS.**

The approval would cover Unit 001's storage and concurrency safety on local macOS filesystems:
- every A1–A9 criterion is met;
- all promoted probes pass;
- formats, digests, the SPEC-008 documents, the C2 binding and the smoke E2E artifacts are byte-for-byte preserved.

Proposed conditions:
1. Linux certification stays a Unit 005 exit criterion. Approving this gate does not certify Linux behaviour.
2. No pre-Unit-001 code may write to a root that new code also writes to. A C2 resume needs the explicit code binding of Q7.
3. Limitation 4 (`_write_bytes_once`) is tracked as technical debt, without modifying SPEC-008.

**Units 002–005 stay unauthorized.** Multi-GPU execution stays **NO-GO**. C2 stays paused and Phase D unstarted.

## 13. Gate decision: G9-STORAGE (architecture review, 2026-11-29)

**APPROVED WITH CONDITIONS.** Unit 001 is accepted for the validated macOS / local POSIX execution environment. Linux certification and real NVIDIA validation remain pending.

| # | Condition | Recorded in |
|---|---|---|
| S-1 | Linux certification remains mandatory in Unit 005 | SPEC-009 §10 Unit 005, §12 |
| S-2 | Pre-Unit-001 writers must never share writable artifact roots with Unit 001 or later writers | SPEC-009 §14; limitation 2 |
| S-3 | C2 remains paused. Before any resume, the code revision and its transitive dependencies must be explicitly bound | SPEC-009 §14 (Q7) |
| S-4 | The SPEC-008 CSV write race is tracked as technical debt TD-1. SPEC-008 is not modified | SPEC-009 §18; limitation 4 |
| S-5 | SIGBUS and disk exhaustion are tracked as operational risks R-1 and R-2 | SPEC-009 §18; limitation 3 |
| S-6 | Disk-capacity preflight and monitoring are requirements of Unit 004 | SPEC-009 §10 Unit 004 |
| S-7 | Permanent lock files are accepted. No automatic lock-file deletion | Limitation 5; `infrastructure/locking.py` |
| S-8 | SIGKILL recovery evidence must not be presented as proof of power-loss durability | Outcome; §5 evidence boundary |
| S-9 | The changed Q3 checkpoint assertion is explicitly accepted | §9 |
