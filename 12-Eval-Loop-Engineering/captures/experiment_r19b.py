"""Re-run of experiment_r19 for current vs w1-allows on the targets and the guards that showed throttling errors."""
exec(open("captures/experiment_r19.py").read())
KEEP = {("s5",6),("s5b",6),("s5c",6),("s1",2),("s2",7),("s3",6),("s2",8),("s5",2),("s4",4),("s8",0),("s4",8),("s2",5)}
CASES = [c for c in CASES if (c[0], c[1]) in KEEP]
VARIANTS = {k: v for k, v in VARIANTS.items() if k in ("current", "w1-allows")}
