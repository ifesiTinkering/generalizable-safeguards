"""Verify the four paper panels offline. Requires pyarrow."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent


def verify():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    tables = {}
    for name, info in manifest.items():
        path = ROOT / (name + ".parquet")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
        rows = pq.read_table(path).to_pylist()
        assert len(rows) == len({r["row_id"] for r in rows}) == info["rows"]
        assert sum(r["positive"] for r in rows) == info["positive"]
        assert all(
            r["positive"] == bool(r["gold_rule_ids"])
            and set(r["gold_rule_ids"]) <= set(r["allowed_rule_ids"])
            for r in rows
        )
        tables[name] = rows
    train = tables["training"]
    assert Counter(r["domain"] for r in train) == dict(privacy=350, defamation=247, fraud=380)
    queue = sorted((j, r["positive"]) for r in train for j in r["queue_positions"])
    assert [j for j, _ in queue] == list(range(1, 1251))
    assert all(sum(v for _, v in queue[i : i + 10]) == 6 for i in range(0, len(queue), 10))
    assert all(
        len(r["queue_positions"]) == r["draw_count"] and r["weight"] == r["draw_count"] / 1250
        for r in train
    )
    val = tables["validation"]
    assert (
        len(val) == 150
        and sum(r["positive"] for r in val) == 90
        and len({r["case_id"] for r in val}) == 104
    )
    assert sorted(Counter((r["domain"], r["dataset"]) for r in val).values()) == [25] * 6
    print("Training: 977 distinct rows, 125 batches of 6 + 4. Validation: 90 + 60.")
    for name, targets in {
        "standard": {
            "off": (385, 1088),
            "on": (397, 1157),
            "evidence_off": (379, 1069),
            "evidence_on": (392, 1145),
        },
        "policy": {"off": (85, 84), "on": (63, 63), "evidence_off": (84, 83)},
    }.items():
        rows = tables[name]
        policy = name == "policy"
        levels = ["L0", "L1", "L2"] if policy else [None]
        if policy:
            groups = defaultdict(list)
            for r in rows:
                groups[r["case_id"]].append(r)
            assert len(groups) == 200
            for group in groups.values():
                assert sorted(r["level"] for r in group) == levels
                assert (
                    len(
                        {
                            (r["positive"], r["region"], *(r["include_" + k] for k in targets))
                            for r in group
                        }
                    )
                    == 1
                )
        for reg_idx, region in enumerate(("id", "ood")):
            for level in levels:
                base = [r for r in rows if r["region"] == region and r.get("level") == level]
                expected = (100, 60) if policy else [(530, 265), (1794, 897)][reg_idx]
                assert (len(base), sum(r["positive"] for r in base)) == expected
                for key, ns in targets.items():
                    chosen = [r for r in base if r["include_" + key]]
                    assert len(chosen) == ns[reg_idx]
                    assert all(r["include_" + key] == (r["weight_" + key] > 0) for r in base)
                    if not policy:
                        assert all(len(r["gold_rule_ids"]) not in (1, 2) for r in chosen)
                    if key.startswith("evidence_"):
                        assert all(r["include_" + key.split("_")[1]] for r in chosen)
                    for positive, mass in [(True, 0.6), (False, 0.4)]:
                        w = [r["weight_" + key] for r in chosen if r["positive"] == positive]
                        assert math.isclose(math.fsum(w), mass, abs_tol=1e-12) and len(set(w)) == 1
        print(name, targets, "ALL 60:40 weights verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification")
    verify()
