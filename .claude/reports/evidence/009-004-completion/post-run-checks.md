# Post-run checks after round B (2026-12-03)

| Check | Result |
|---|---|
| Smoke listing re-derived (read-only; pipeline not rerun) | `a680a938202ad76d0f65cbadab675c3b419011870e1147ed347d4c1c2073b704`: identical to the durable baseline |
| Opt-in smoke artifact test | 1 passed |
| Golden digest suites | 3 passed; fixture SHA-256 in `spec008-and-goldens.md` |
| C2 binding | `14fd2818ceec5c424f17700473d07c2c713567066ab866ceb72ff377bf0d3039`: identical; all 11 bound files per file in `c2-bound-files.md` |
| ruff check, ruff format --check (291 files), strict mypy (206 files) | Clean |
| Orphaned worker processes | None |
| BLOCKED BY HARDWARE skips | 17 per full suite |
