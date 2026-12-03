"""Golden enforced (`execution-profile/2`) identities for SPEC-009 Unit 003.

Synthetic, host-independent profiles. They pin the canonical form of enforced numerics and show
that enforced and observed profiles derive distinct identities. The v1 goldens
(`goldens-v1.json`) and the Unit 002 goldens (`goldens-v2.json`) are separate and unchanged.

    python -m tests.numerics_goldens [out.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

GOLDENS_ENFORCED = Path(__file__).parent / "fixtures" / "spec009" / "goldens-v2-enforced.json"


def compute_goldens_enforced() -> dict[str, Any]:
    from domain.hashing import canonical_json
    from tests.contract.test_identity_v2 import experiment_v2, v2_of
    from tests.execution_support import make_profile, make_profile_v2

    out: dict[str, Any] = {"profiles": {}, "identities": {}}
    for kind in ("cpu", "mps", "cuda"):
        enforced, observed = make_profile_v2(kind), make_profile(kind)
        out["profiles"][kind] = {
            "canonical": canonical_json(enforced),
            "digest": enforced.digest,
            "ref": enforced.ref,
        }
        out["identities"][kind] = {
            "store_id_enforced": v2_of(enforced).store_id,
            "store_id_observed": v2_of(observed).store_id,
            "experiment_enforced": experiment_v2(enforced).identity,
            "experiment_observed": experiment_v2(observed).identity,
        }
    return out


if __name__ == "__main__":
    text = json.dumps(compute_goldens_enforced(), indent=1, sort_keys=True) + "\n"
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
