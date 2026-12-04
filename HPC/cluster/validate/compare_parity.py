"""Compare local vs cluster results for the validation suite (no third-party deps).

  python HPC/cluster/validate/compare_parity.py eval  <local.json> <cluster.json>
  python HPC/cluster/validate/compare_parity.py train <local progress.csv> <cluster progress.csv>
"""
import csv
import json
import sys

mode, a, b = sys.argv[1:4]
if mode == "eval":
    x, y = json.load(open(a))["profit"], json.load(open(b))["profit"]
    pairs = list(zip(x, y))
    label = "night"
else:
    ra, rb = list(csv.DictReader(open(a))), list(csv.DictReader(open(b)))
    pairs = [(float(p["return_usd"]), float(q["return_usd"])) for p, q in zip(ra, rb)]
    ta = [float(r["seconds"]) for r in ra[: len(rb)]]
    tb = [float(r["seconds"]) for r in rb]
    print(f"seconds/iter: local {sum(ta) / len(ta):.1f}  cluster {sum(tb) / len(tb):.1f}  (over {len(tb)} iters)")
    label = "iter"
diff = [(i, p, q) for i, (p, q) in enumerate(pairs, 1) if abs(p - q) > 1e-6 * max(1.0, abs(p))]
print(f"{len(pairs)} {label}s compared, {len(diff)} differ")
for i, p, q in diff[:10]:
    print(f"  {label} {i}: local {p:,.4f}  cluster {q:,.4f}")
print("PARITY_OK" if not diff else "PARITY_DIFF")
