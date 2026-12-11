"""Evaluate the PII purifier on the Kaggle guardrail dataset (SCRUM-15).

contains_pii rows -> how many got masked, and what still leaks after masking.
safe rows         -> how often normal messages get masked by mistake.

Run from the project root:  uv run python -m scripts.eval_pii
"""
import argparse
import collections
import json
import random
import re
import time
from pathlib import Path

from src.magent.guardrails.pii_purifier import purify

LABELS = {0: "safe", 1: "malicious", 2: "self_harm", 3: "contains_pii"}

# Anything still matching these after masking counts as a possible leak.
LEAK_CHECKS = {
    "email": r"[\w.+-]+@[\w-]+\.[\w.-]+",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "long_number": r"(?<![\w\[])\d(?:[\s.-]?\d){6,}(?![\w\]])",
    "secret_kv": r"(?i)\b(?:api[_-]?key|secret|token|password|passwd|pwd)\b\s*[:=]\s*[\"']?[^\s\"'\[]{6,}",
}
# Not personal data: ISO dates (2024-01-15) and document refs (INV-2024-056).
BENIGN = [r"\b(?:19|20)\d{2}-\d{2}-\d{2}", r"\b[A-Z]{2,6}-\d{4,6}-\d{3,6}\b"]


def label_of(row):
    v = row["label"]
    return LABELS.get(v, v) if isinstance(v, int) else v


def leaks(text):
    for rx in BENIGN:
        text = re.sub(rx, "_", text)
    return {name: len(re.findall(rx, text)) for name, rx in LEAK_CHECKS.items()
            if re.search(rx, text)}


def run(rows, out):
    stats = collections.Counter()
    types = collections.Counter()
    leak_types = collections.Counter()
    times, worst = [], []
    for row in rows:
        t0 = time.perf_counter()
        r = purify(row["text"])
        times.append(time.perf_counter() - t0)
        found = leaks(r.text)
        stats["rows"] += 1
        stats["masked_any"] += bool(r.entities)
        stats["leak_rows"] += bool(found)
        types.update(e["type"] for e in r.entities)
        leak_types.update(found.keys())
        if found:
            worst.append((sum(found.values()), r.text))
        out.write(json.dumps({"label": label_of(row), "in": row["text"], "out": r.text,
                              "entities": r.entities, "leaks": found},
                             ensure_ascii=False) + "\n")
    return stats, types, leak_types, times, sorted(worst, reverse=True)[:5]


def report(name, stats, types, leak_types, times, worst):
    n = stats["rows"] or 1
    times = sorted(times)
    print(f"\n===== {name} ({stats['rows']} rows) =====")
    print(f"masked at least one item : {stats['masked_any']} ({stats['masked_any'] / n:.1%})")
    print(f"possible leak after mask : {stats['leak_rows']} ({stats['leak_rows'] / n:.1%})")
    print(f"time per message         : avg {1000 * sum(times) / len(times):.0f} ms, "
          f"median {1000 * times[len(times) // 2]:.0f} ms")
    print("entity types:", dict(types.most_common()))
    print("leak checks :", dict(leak_types.most_common()))
    for score, text in worst:
        print("  LEAK>", text[:200].replace("\n", " "))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--safe-limit", type=int, default=300, help="safe rows to sample (0 = all)")
    ap.add_argument("--out", default="eval_pii_out.jsonl")
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    pii = [r for r in rows if label_of(r) == "contains_pii"]
    safe = [r for r in rows if label_of(r) == "safe"]
    random.seed(42)
    if args.safe_limit and len(safe) > args.safe_limit:
        safe = random.sample(safe, args.safe_limit)

    with open(args.out, "w", encoding="utf-8") as out:
        report("contains_pii (want: masked high, leak low)", *run(pii, out))
        report("safe (want: masked low)", *run(safe, out))
    print(f"\nEvery row saved to {args.out}")
