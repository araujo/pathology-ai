# SPEC-008 protocol preservation and golden fixtures (2026-12-03)

Paths compared with `git diff` against `73fd6fc` (pre-SPEC-009) and `4ee806f` (Unit 003); working tree, uncommitted.

| Path set | vs 73fd6fc | vs 4ee806f |
|---|---|---|
| `.claude/specs/008*` | unchanged | unchanged |
| `pipelines/wsi-patch-embedding-uni.v1.yaml` | unchanged | unchanged |
| `pipelines/wsi-tissue-patch-extraction.v1.yaml` | unchanged | unchanged |
| `projects/cohorts` | unchanged | unchanged |
| `.claude/reports/008-phase-c2-execution-plan.md` | unchanged | unchanged |
| `tests/fixtures/spec009` | 3 files added by Units 001–003 (the goldens themselves) | unchanged |

## Golden fixtures (SHA-256)

- `tests/fixtures/spec009/goldens-v1.json`: `4bf0b709f95bddb85787ae218d97e86daebe296ffdb904ceb8694e853385f1da`
- `tests/fixtures/spec009/goldens-v2-enforced.json`: `6027c04f5f45a499c1b1569b9bd143d70b39e8399afa10b362aa25a11d16b2ff`
- `tests/fixtures/spec009/goldens-v2.json`: `1a5395ffcec0cf789319fdb872ebdc482bdc4246b3c022a40db9e35991843364`

The golden suites (v1, Unit 002 v2, Unit 003 enforced) reproduce these fixtures in the final runs (see `final-*.txt`).
