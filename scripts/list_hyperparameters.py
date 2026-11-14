#!/usr/bin/env python3
"""Print the 27 locked (architecture × experiment × fold) hyperparameter winners."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ge_gates.hyperparams import list_studies, load_catalog  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=None)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    rows = list_studies()
    if args.model:
        rows = [r for r in rows if r["architecture"] == args.model]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(f"{'architecture':20s} {'experiment':28s} {'fold':22s} {'lr':12s} {'wd':12s} {'drop':6s}")
    for r in rows:
        print(
            f"{r['architecture']:20s} {r['experiment']:28s} {r['fold']:22s} "
            f"{r['learning_rate']:.4e} {r['weight_decay']:.4e} {r['dropout']:.2f}"
        )
    print(f"\n{len(rows)} configs (catalog: {load_catalog()['selection_rule']})")


if __name__ == "__main__":
    main()
