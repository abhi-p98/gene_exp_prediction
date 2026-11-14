"""Assemble feature_store/{human,mouse} from extraction intermediates."""

from __future__ import annotations

import json
from typing import Any

from extraction.bootstrap import ensure_sys_path
from extraction.config import feature_sources_for_assemble


def run(species: str = "both", force: bool = False) -> dict[str, Any]:
    ensure_sys_path()
    # Inject default feature_sources into paths config when user has not set them.
    from ge_gates.paths import get_paths

    paths = get_paths(reload=True)
    defaults = feature_sources_for_assemble()
    fs = dict(paths.get("feature_sources") or {})
    for sp, mapping in defaults.items():
        cur = dict(fs.get(sp) or {})
        for k, v in mapping.items():
            cur.setdefault(k, v)
        fs[sp] = cur
    paths["feature_sources"] = fs
    # mutate cached paths
    from ge_gates import paths as paths_mod

    paths_mod._PATHS = paths

    from ge_gates.data.store import build_human, build_mouse

    out: dict[str, Any] = {}
    if species in ("human", "both"):
        out["human"] = build_human(force=force)
    if species in ("mouse", "both"):
        out["mouse"] = build_mouse(force=force)
    return {
        k: {"n_rows": v.get("n_rows"), "arrays": list((v.get("arrays") or {}).keys())}
        for k, v in out.items()
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--species", choices=["human", "mouse", "both"], default="both")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    print(json.dumps(run(args.species, force=args.force), indent=2))
