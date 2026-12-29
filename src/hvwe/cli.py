"""hvwe replay / eval CLI. Perception dumps are produced by the eyes runner."""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="hvwe")
    sub = parser.add_subparsers(dest="cmd", required=True)

    replay = sub.add_parser("replay", help="CPU replay of observation dumps")
    replay.add_argument("--dump", action="append", required=True, help="observation npz; repeat for visits")
    replay.add_argument("--out", default="replay_out")

    ev = sub.add_parser("eval", help="check a replay report against ground truth")
    ev.add_argument("--report", required=True)
    ev.add_argument("--truth", default="eval/ground_truth.yaml")
    ev.add_argument("--visit", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "replay":
        from .replay import replay_visits
        result = replay_visits(args.dump, out_dir=args.out)
        print(json.dumps({"visits": len(result["visits"]), "out": args.out}))
        return 0
    from .eval_gate import evaluate_file
    result = evaluate_file(args.report, args.truth, args.visit)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
