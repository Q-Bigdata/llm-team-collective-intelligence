"""Audit completeness and call errors across design shards and raw episode JSONL files.

Usage:
    python code/audit.py [--design data/design] [--raw data/raw]
"""
import argparse
import collections
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--design", type=Path, default=root / "data" / "design")
    parser.add_argument("--raw", type=Path, default=root / "data" / "raw")
    args = parser.parse_args()

    specs = {}
    for path in sorted(args.design.glob("shard*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    spec = json.loads(line)
                    specs[spec["eid"]] = spec

    rec = {}
    dup = 0
    errs = collections.Counter()
    ncalls = 0
    for path in sorted(args.raw.glob("raw_*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                d = json.loads(line)
                if d["spec"]["eid"] in rec:
                    dup += 1
                if d.get("done"):
                    rec[d["spec"]["eid"]] = d
                for call in d["calls"]:
                    ncalls += 1
                    if call.get("err"):
                        errs[str(call["err"])[:80]] += 1

    missing = [eid for eid in specs if eid not in rec]
    summary = dict(
        n_specs=len(specs),
        n_recorded=len(rec),
        missing=len(missing),
        duplicates=dup,
        calls=ncalls,
        call_errors=dict(errs),
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
