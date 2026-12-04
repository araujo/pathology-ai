# Evidence — SPEC-009 Unit 005-A (2026-12-04)

Engineering host: macOS (Darwin 27.2), Apple M4 Pro, CPU/MPS, torch 2.14.1, no CUDA. Working tree on `151304a`, uncommitted. Host names and paths redacted. No hardware test was executed; nothing here is NVIDIA evidence.

| File | Content |
|---|---|
| `default-suite.txt` | Full default suite: 1252 passed, 86 skipped (every skip reason) |
| `surgen-smoke-suite.txt` | Full suite with SurGen and smoke roots (authoritative run 2): 1254 passed, 84 skipped |
| `surgen-run1-misconfigured.txt` | Run 1 of the above: 2 failures caused by wrong environment values (preserved) |
| `stress-hardkill-suite.txt` | Stress (100 trials) + hard-kill, run 2: 234 passed |
| `stress-run1-failed.txt` | Run 1: 233 passed, 1 failure of the unchanged Round A margin test (O-G3; preserved) |
| `preservation-checks.md` | Smoke listing, C2 binding and 11 bound files, SPEC-008 paths, goldens, default identity version |

Report: `.claude/reports/009-005-A-implementation-report.md`.

**Consolidation after C-A1 … C-A5 (authoritative, first runs):**

| File | Content |
|---|---|
| `final-default-suite.txt` | 1264 passed, 95 skipped, with the validation status block |
| `final-surgen-smoke-suite.txt` | 1266 passed, 93 skipped |
| `final-stress-hardkill-suite.txt` | 230 passed (100 trials) |
| `final-preservation-checks.md` | Smoke listing, C2 binding, 11/11 files, SPEC-008, goldens, registry, identity version |
