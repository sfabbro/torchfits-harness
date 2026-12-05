import os, shutil, statistics, sys, time
import torchfits as T
root = sys.argv[1]
staged = sorted(os.path.join(root, "srv", "small", n) for n in os.listdir(os.path.join(root, "srv", "small")))
cache = sorted(os.path.join(root, "cache", n) for n in os.listdir(os.path.join(root, "cache")) if n.endswith(".fits"))
fresh_dir = os.path.join(root, "fresh"); shutil.rmtree(fresh_dir, ignore_errors=True); os.makedirs(fresh_dir)
fresh = []
for p in staged:
    q = os.path.join(fresh_dir, os.path.basename(p)); shutil.copyfile(p, q); fresh.append(q)
time.sleep(4)
def bench(name, paths, n=150):
    f = lambda: [T.read(p, hdu=0, mode="image", mmap="auto") for p in paths]
    for _ in range(5): f()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return statistics.median(ts) / len(paths) * 1e6
res = {k: [] for k in ("staged", "cache", "fresh")}
for r in range(4):
    for k, ps in (("staged", staged), ("cache", cache), ("fresh", fresh)):
        res[k].append(bench(k, ps))
for k, v in res.items():
    print(f"{k:7s} {statistics.median(v):6.1f} us/item  {[round(x, 1) for x in v]}")
