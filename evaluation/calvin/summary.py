"""summary.json of an evaluation from its receipts: average chain length, success at each
chain step, per-task success (and what the robot did instead on failures), latency."""

import json
from collections import Counter

import numpy as np

from evaluation.calvin.common import atomic_json


def summarize(output):
    contract = json.loads((output / "contract.json").read_text())
    receipts = [json.loads(p.read_text()) for p in sorted((output / "receipts").glob("*.json"))]
    length = contract["config"]["sequence_length"]
    completed = [r["completed"] for r in receipts]
    count = max(len(completed), 1)
    success, failure = Counter(), Counter()
    instead = {}
    for receipt in receipts:
        if "failed_instead" in receipt:
            task = receipt["tasks"][receipt["completed"]]
            did = receipt["failed_instead"]["any_step"]
            instead.setdefault(task, Counter())[", ".join(did) or "nothing"] += 1
        for task in receipt["tasks"][: receipt["completed"]]:
            success[task] += 1
        if receipt["completed"] < len(receipt["tasks"]):
            failure[receipt["tasks"][receipt["completed"]]] += 1
    latencies = [value for r in receipts for value in r.get("latencies", [])]

    def stats(values):
        values = np.asarray([v for v in values if v is not None], dtype=np.float64)
        if not len(values):
            return None
        return {"mean": float(values.mean()), "median": float(np.median(values)),
                "p90": float(np.percentile(values, 90)), "calls": int(len(values))}

    timing = None
    if any("timings" in r for r in receipts):
        # calls that encoded a new instruction (one per instruction per lane) are left out
        keep = [(r["timings"], i) for r in receipts if "timings" in r
                for i, miss in enumerate(r["timings"]["text_miss"]) if not miss]
        timing = {key: stats(t[key][i] for t, i in keep) for key in ("model", "encode", "total")}
        timing["text_cache_misses_excluded"] = sum(
            sum(r["timings"]["text_miss"]) for r in receipts if "timings" in r)
    result = {
        "chains": len(completed),
        "requested_chains": contract["num_sequences"],
        "coverage": "full" if len(completed) == contract["num_sequences"] == 1000 else "subset",
        "avg_len": float(np.mean(completed)) if completed else 0.0,
        "chain_success": {str(i): sum(c >= i for c in completed) / count
                          for i in range(1, length + 1)},
        "mean_latency_seconds": float(np.mean(latencies)) if latencies else None,
        "median_latency_seconds": float(np.median(latencies)) if latencies else None,
        "timing_seconds": timing,
        "tasks": {task: {"success": success[task], "total": success[task] + failure[task],
                         **({"failed_instead": dict(instead[task].most_common())}
                            if task in instead else {})}
                  for task in sorted(set(success) | set(failure))},
    }
    atomic_json(output / "summary.json", result)
    from evaluation.calvin.videos import organize

    organize(output)   # videos/by_task/ and videos/by_length/ links
    print(json.dumps({k: v for k, v in result.items() if k != "tasks"}, indent=2))
    return result
