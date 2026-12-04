"""Warm remote DataLoader epoch: torchfits FitsImageDataset(urls, cache) vs fitsio on staged paths.

128 x 64x64 float32 stamps served over localhost HTTP; interleaved epochs; --profile for cProfile.
"""
import functools, http.server, os, shutil, statistics, sys, threading, time
import numpy as np, torch
from torch.utils.data import DataLoader, Dataset

root = sys.argv[1]
prof = "--profile" in sys.argv
src = os.path.join(root, "srv", "small"); os.makedirs(src, exist_ok=True)
rng = np.random.default_rng(0)
names = [f"s{i:04d}.fits" for i in range(128)]
for n in names:
    p = os.path.join(src, n)
    if not os.path.exists(p):
        from astropy.io import fits
        fits.PrimaryHDU(rng.standard_normal((64, 64)).astype(np.float32)).writeto(p)
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=os.path.join(root, "srv"))
handler.log_message = lambda *a, **k: None
class _Srv(http.server.ThreadingHTTPServer):
    request_queue_size = 256
srv = _Srv(("127.0.0.1", 0), handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
port = srv.server_address[1]
urls = [f"http://127.0.0.1:{port}/small/{n}" for n in names]
cache = os.path.join(root, "cache"); shutil.rmtree(cache, ignore_errors=True); os.makedirs(cache)

import torchfits
try:
    import fitsio
except ImportError:
    fitsio = None
from torchfits.data import FitsImageDataset
print("torchfits", torchfits.__version__, torchfits.__file__)

def consume(loader):
    n = 0
    for _ in loader: n += 1
    return n

def tf_epoch():
    ds = FitsImageDataset(list(urls), hdu=0, cache_dir=cache, return_label=False)
    return consume(DataLoader(ds, batch_size=16, num_workers=0))

staged = [os.path.join(src, n) for n in names]
class DS(Dataset):
    def __len__(self): return len(staged)
    def __getitem__(self, i):
        a = fitsio.read(staged[i], ext=0)
        return torch.from_numpy(a.astype(a.dtype.newbyteorder("="), copy=False))[None]
def fitsio_epoch():
    return consume(DataLoader(DS(), batch_size=16, num_workers=0))

tf_local_ds = None
def tf_local_epoch():
    ds = FitsImageDataset(list(staged), hdu=0, return_label=False)
    return consume(DataLoader(ds, batch_size=16, num_workers=0))

tf_epoch(); time.sleep(4); tf_epoch()  # warm the cache, then let files age past 3 s
arms = {"torchfits_urls_warm": tf_epoch, "torchfits_local_paths": tf_local_epoch}
if fitsio is not None:
    arms["fitsio_staged"] = fitsio_epoch
if prof:
    import cProfile, pstats
    pr = cProfile.Profile(); pr.enable()
    for _ in range(50): tf_epoch()
    pr.disable()
    pstats.Stats(pr).sort_stats("tottime").print_stats(30)
    sys.exit()
for f in arms.values():
    for _ in range(5): f()
s = {k: [] for k in arms}; keys = list(arms)
for r in range(60):
    for i in range(len(keys)):
        k = keys[(i + r) % len(keys)]
        t = time.perf_counter(); arms[k](); s[k].append((time.perf_counter() - t) * 1e3)
for k in keys:
    m = statistics.median(s[k]); print(f"{k:<24} {m:7.3f} ms/epoch  {m/128*1e3:6.1f} us/item")
print(f"url overhead {(statistics.median(s['torchfits_urls_warm'])-statistics.median(s['torchfits_local_paths']))/128*1e3:5.2f} us/item")
