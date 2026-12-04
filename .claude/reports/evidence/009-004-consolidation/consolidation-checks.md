# Unit 004 consolidation checks (2026-12-04, after G9-ORCHESTRATION approval)

**Subject:** `git diff 4ee806f 151304a`. Unit 004 was found already committed by the owner as `151304a` ("Added infra specs") and present on `origin/main`. No commit was created and no history was rewritten.
**Host:** macOS M4 Pro, CPU/MPS, torch 2.14.1, no CUDA. Host paths are redacted.

| # | Check | Result |
|---|---|---|
| 1 | Every changed path is in the approved Unit 004 scope: `.claude/` governance and evidence, `domain/`, `application/embedding_service.py`, `infrastructure/`, `plugins/models/device_assignment.py`, `bootstrap.py`, `cli.py`, `pyproject.toml` (one script entry), `tests/` | Pass: 59 files; no path outside the scope |
| 2 | O-C1 … O-C6 accounted for | Pass: report §11, §12; spec §14; tests listed in report §12 |
| 3 | Round A and round B evidence persisted | Pass: `009-004-completion/roundA-*.txt` (2/2/1 failures preserved), `roundB-*.txt` |
| 4 | Test counts reconcile | Pass. Default: 1088 + 48 = 1136 passed / 70 skipped (958 + 178; 65 + 5). Round A: 1134 + 2 failed = 1136. SurGen: 1138 / 68. Stress + hard-kill: 225 + 4 = 229. BLOCKED BY HARDWARE: 17 |
| 5 | Re-run on HEAD `151304a`, default environment | **1136 passed, 70 skipped, 0 failed** (7 min 27 s); skip list identical to round B; 17 BLOCKED BY HARDWARE; no orphan workers (`head-151304a-default.txt`) |
| 6 | Golden digests | Pass: `goldens-v1.json` `4bf0b709…`, `goldens-v2.json` `1a5395ff…`, `goldens-v2-enforced.json` `6027c04f…`, unchanged; the golden suites pass inside check 5 |
| 7 | Smoke listing (read-only re-derivation; pipeline not rerun) | Pass: 200 files, `a680a938202ad76d0f65cbadab675c3b419011870e1147ed347d4c1c2073b704` |
| 8 | C2 binding (`c2_preflight.py --print-binding \| shasum -a 256`, and `c2-binding.json`) | Pass: `14fd2818ceec5c424f17700473d07c2c713567066ab866ceb72ff377bf0d3039` |
| 9 | All 11 C2-bound files, per file against the binding | Pass: 11/11 identical |
| 10 | SPEC-008 protocol | Pass: `.claude/specs/008*`, `projects/cohorts`, v1 pipelines and the C2 plan have no diff against `73fd6fc` or `4ee806f` |
| 11 | No restricted data, credentials, WSI, weights, embeddings, checkpoints or generated scientific artifacts | Pass: no binary files; no data, weight or array extensions; no token or key patterns |
| 12 | Evidence free of restricted information or unintended host secrets | **Pass with a note:** the round A failure tracebacks (`roundA-final-*.txt`) contain the engineering host's name inside slot ids (`cpu@<hostname>`) and worker pids. The same hostname was already in committed, pushed files before SPEC-009 (`cohort.yaml`, `cohort-manifest.json`, SPEC-008 reports), so nothing new was disclosed. Not a secret. Recorded, not rewritten (O-G3 requires preserving round A) |
| 13 | Default identity version | Pass: still 1 (`application/mil_training.py`, `infrastructure/mil_config.py`). Only orchestrated job specs use 2 (`domain/orchestration.ORCHESTRATED_IDENTITY_VERSION`), as approved |

**Integrity issues requiring a stop:** none in content.

**Process discrepancy, reported:** the commit already exists and is published under a different message. It is raised as Q-V13 in the Unit 005 spec.
