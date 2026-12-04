# Preservation checks (Unit 005-A, 2026-12-04; read-only; smoke pipeline not rerun)

## Smoke listing
files: 200
listing: a680a938202ad76d0f65cbadab675c3b419011870e1147ed347d4c1c2073b704
persisted listing file sha: a680a938202ad76d0f65cbadab675c3b419011870e1147ed347d4c1c2073b704

## C2 binding
binding: 14fd2818ceec5c424f17700473d07c2c713567066ab866ceb72ff377bf0d3039

| File | Bound | Current | Result |
|---|---|---|---|
| `.claude/reports/008-phase-c2-execution-plan.md` | `08865f02abb5cc72…` | `08865f02abb5cc72…` | identical |
| `pipelines/wsi-patch-embedding-uni.v1.yaml` | `cb08989a1ad5d6f4…` | `cb08989a1ad5d6f4…` | identical |
| `pipelines/wsi-tissue-patch-extraction.v1.yaml` | `2fe5e6ce83e2263d…` | `2fe5e6ce83e2263d…` | identical |
| `projects/cohorts/surgen-msi/c2-pilot/c2_preflight.py` | `849a0125df25bf38…` | `849a0125df25bf38…` | identical |
| `projects/cohorts/surgen-msi/c2-pilot/c2_wsi.py` | `96fc3f19cb5a46f0…` | `96fc3f19cb5a46f0…` | identical |
| `projects/cohorts/surgen-msi/inventories/pai-wsi-inventory-783f44e2ea71bead23ce78c80f069e12/wsi-inventory.json` | `4d8b53a5152e0178…` | `4d8b53a5152e0178…` | identical |
| `projects/cohorts/surgen-msi/manifests/v1/cohort-manifest.json` | `f7748332c6ce866e…` | `f7748332c6ce866e…` | identical |
| `projects/cohorts/surgen-msi/manifests/v1/reconciliation.csv` | `69c3728c64ede8bc…` | `69c3728c64ede8bc…` | identical |
| `projects/cohorts/surgen-msi/manifests/v1/split.csv` | `48105e865e68cd33…` | `48105e865e68cd33…` | identical |
| `projects/cohorts/surgen-msi/pilot.yaml` | `333fe05fa510af95…` | `333fe05fa510af95…` | identical |
| `projects/cohorts/surgen-msi/pilots/pai-pilot-5da7534bcaa4d30c93f4eae703b3d479/pilot-selection.json` | `bc320a1b502e816e…` | `bc320a1b502e816e…` | identical |

All 11 bound files identical: True (11/11)

## SPEC-008 protocol and C2-bound paths vs 151304a
```
(empty diff = unchanged)
```

## Goldens
- `tests/fixtures/spec009/goldens-v1.json`: `4bf0b709f95bddb8…` (diff vs 151304a: none)
- `tests/fixtures/spec009/goldens-v2-enforced.json`: `6027c04f5f45a499…` (diff vs 151304a: none)
- `tests/fixtures/spec009/goldens-v2.json`: `1a5395ffcec0cf78…` (diff vs 151304a: none)

## Default identity version
    application/mil_training.py:292:        identity_version: Literal[1] = 1,
    application/mil_training.py:339:        identity_version: int = 1,
    infrastructure/mil_config.py:92:    identity_version: int = 1
    infrastructure/mil_config.py:208:    identity_version, numerics = 1, None
    domain/orchestration.py:70:ORCHESTRATED_IDENTITY_VERSION = 2

## Smoke listing after all suite runs
a680a938202ad76d0f65cbadab675c3b419011870e1147ed347d4c1c2073b704 (200 files expected; opt-in smoke test ran read-only)
