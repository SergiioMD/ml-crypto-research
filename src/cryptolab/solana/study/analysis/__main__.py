"""CLI: ``python -m cryptolab.solana.study.analysis <stage> --out reports/03_solana_preregistered/gate_a_new``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cryptolab.config import REPO_ROOT, load_config
from cryptolab.solana.study.analysis.stages import STAGES, Layout, StageError, run_stage


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cryptolab.solana.study.analysis",
        description="Gate A analysis, one stage at a time.",
    )
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="output directory (relative paths are taken from the repo root)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="study data directory (default: <data_root>/puerta_a)",
    )
    args = parser.parse_args(argv)
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    data_dir = args.data_dir or load_config().paths.data_root / "puerta_a"
    try:
        result = run_stage(args.stage, Layout(repo_root=REPO_ROOT, data_dir=data_dir, out=out))
    except StageError as error:
        print(
            f"STAGE REFUSED: {error}".encode("ascii", "backslashreplace").decode("ascii"),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(result, indent=1, ensure_ascii=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
