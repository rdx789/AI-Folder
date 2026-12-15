exec(open("captures/experiment_b.py").read())
KEEP = {("s2", 0), ("s2", 11), ("s4", 1), ("s2", 5), ("s2", 8), ("s4", 7), ("s3", 0), ("s5", 0)}
CASES = [c for c in CASES if (c[0], c[1]) in KEEP]
VARIANTS = {k: v for k, v in VARIANTS.items() if k in ("current", "g3-both")}
