"""The ``remote`` suite for ``bench_ab``: remote workflows, cold and warm.

Each case is one task on one source (``http``: the throttled HTTP server;
``s3``: MinIO behind the throttling proxy; ``pub``: public archive files in
open-data S3 buckets, read anonymously; ``fs``: a local directory standing
in for ``$PROJECT``), timed for torchfits (``tf_adapter``) and for the
alternative workflows: astropy ``fits.open(url,
use_fsspec=True)`` and ``.section``, fsspec/s3fs/obstore raw reads,
``s5cmd``, ``aws s3 cp``, ``rclone``, ``cp``/``rsync``, and fitsio on a
staged copy.

Cases read the servers from ``TFH_REMOTE_*`` (``benchmarks.remote.servers``)
and the dataset from its manifest; ``bench-remote`` sets both up. Cold cases
empty every cache before each timed call (an untimed ``before`` hook); warm
cases fill it once in ``prepare``. Every call reports, untimed: bytes over the
network, requests (HTTP) or connections (S3), objects fetched, the payload
size and item count (for MB/s and samples/s), and the cache hit rate.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from benchmarks.ab_cases import Case, Factory, SkipArm
from benchmarks.remote import tools
from benchmarks.remote import tf_adapter as tfa

R = ("remote",)


# --------------------------------------------------------------------------
# Environment: dataset, sources, probes
# --------------------------------------------------------------------------


def _env(name: str) -> str:
    v = os.environ.get(name, "").strip()
    if not v:
        raise SkipArm(f"{name} unset: run through `pixi run bench-remote`")
    return v


@lru_cache(maxsize=None)
def manifest() -> dict[str, Any]:
    from benchmarks.remote.datasets import load_manifest

    return load_manifest(Path(_env("TFH_REMOTE_DATA")))


def data_dir() -> Path:
    return Path(_env("TFH_REMOTE_DATA"))


# Public archive files in AWS open-data buckets (us-east-1), read anonymously
# (``pub`` cases, ``TFH_REMOTE_PUBLIC=1``). Each path starts with its bucket.
# Sizes and HDU layouts were read from the objects on 2026-12-03; the cutout
# boxes are (x1, y1, x2, y2) inside the image HDU.
PUBLIC_FILES: dict[str, dict[str, Any]] = {
    "hst_drc": {
        # HST ACS drizzled image: SCI is HDU 1, 4420 x 4224 float32.
        "path": "stpubdata/hst/public/j8pu/j8pu0y010/j8pu0y010_drc.fits",
        "bytes": 224202240,
        "hdu": 1,
        "cutout": [2000, 2000, 2256, 2256],
        "itemsize": 4,
    },
    "ps1_rice": {
        # Pan-STARRS1 r-band stack: HDU 1 is RICE_1, 6240 x 6243, scaled int16.
        "path": "stpubdata/panstarrs/ps1/public/rings.v3.skycell/1334/045/"
        "rings.v3.skycell.1334.045.stk.r.unconv.fits",
        "bytes": 67553280,
        "hdu": 1,
        "cutout": [3000, 3000, 3256, 3256],
        "itemsize": 4,
    },
}
PUBLIC_REGION = "us-east-1"


def entry(name: str) -> dict[str, Any]:
    if name in PUBLIC_FILES:
        return dict(PUBLIC_FILES[name])
    return dict(manifest()["files"][name])


def external() -> bool:
    """Real endpoints (CANFAR, HPC, cloud): no control endpoints to count bytes."""
    return os.environ.get("TFH_REMOTE_EXTERNAL", "").strip() == "1"


class Source:
    """Where a case reads from, and how its traffic is counted.

    ``http`` and ``s3`` are the lane's local servers, or real endpoints with
    ``TFH_REMOTE_EXTERNAL=1`` (then nothing is counted); ``vos`` is a CANFAR
    VOSpace container (``TFH_REMOTE_VOS``, real endpoints only); ``fs`` is a
    directory (``TFH_REMOTE_DATA``, e.g. on ``$PROJECT``).
    """

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.counted = not external()
        if kind == "http":
            self.base = _env("TFH_REMOTE_HTTP")
        elif kind == "s3":
            skip = os.environ.get("TFH_REMOTE_S3_SKIP", "").strip()
            if skip:
                raise SkipArm(f"no S3 server: {skip}")
            self.bucket = _env("TFH_REMOTE_S3_BUCKET")
            self.endpoint = os.environ.get("TFH_REMOTE_S3_ENDPOINT", "").strip()
            self.ctl = _env("TFH_REMOTE_S3_CTL") if self.counted else ""
            # Keys under a prefix let one bucket hold several tiers.
            self.prefix = os.environ.get("TFH_REMOTE_S3_PREFIX", "").strip("/")
        elif kind == "pub":
            if os.environ.get("TFH_REMOTE_PUBLIC", "").strip() != "1":
                raise SkipArm(
                    "TFH_REMOTE_PUBLIC unset: the public-bucket cases read AWS "
                    "open data over the internet"
                )
            self.counted = False
        elif kind == "vos":
            base = os.environ.get("TFH_REMOTE_VOS", "").strip()
            if not base:
                raise SkipArm(
                    "TFH_REMOTE_VOS unset: VOSpace cases run on CANFAR only "
                    "(scripts/canfar_remote_lane.sh)"
                )
            self.base = base.rstrip("/")
            self.counted = False
        elif kind == "fs":
            self.counted = False
        else:
            raise ValueError(kind)

    def _rel(self, rel: str) -> str:
        return f"{self.prefix}/{rel}" if getattr(self, "prefix", "") else rel

    def url(self, rel: str) -> str:
        if self.kind in ("http", "vos"):
            return f"{self.base}/{rel}"
        if self.kind == "s3":
            return f"s3://{self.bucket}/{self._rel(rel)}"
        if self.kind == "pub":
            return f"s3://{rel}"
        return str(data_dir() / rel)

    def key(self, rel: str) -> str:
        """``bucket/key`` (s3fs, rclone)."""
        if self.kind == "pub":
            return rel
        return f"{self.bucket}/{self._rel(rel)}"

    def object(self, rel: str) -> str:
        """The key inside the bucket (obstore)."""
        if self.kind == "pub":
            return rel.split("/", 1)[1]
        return self._rel(rel)

    def store_bucket(self, rel: str) -> str:
        """The bucket holding ``rel`` (obstore)."""
        if self.kind == "pub":
            return rel.split("/", 1)[0]
        return self.bucket

    def endpoint_args(self) -> list[str]:
        """Global flags for the S3 CLIs (s5cmd before the command, aws after)."""
        if self.kind == "pub":
            return ["--no-sign-request"]
        return ["--endpoint-url", self.endpoint] if self.endpoint else []

    def reset(self) -> None:
        if not self.counted:
            return
        if self.kind == "http":
            from benchmarks.remote.httpserver import ctl

            ctl(self.base, "reset", {})
        elif self.kind == "s3":
            from benchmarks.remote.proxy import proxy_ctl

            proxy_ctl(self.ctl, "reset", {})

    def stats(self) -> dict[str, float]:
        if not self.counted:
            return {}
        if self.kind == "http":
            from benchmarks.remote.httpserver import ctl

            s = ctl(self.base, "stats")
            return {
                "net_bytes": s["bytes_sent"],
                "requests": s["requests"],
                "range_requests": s["range_requests"],
                "objects_fetched": s["objects_fetched"],
            }
        if self.kind == "s3":
            from benchmarks.remote.proxy import proxy_ctl

            s = proxy_ctl(self.ctl, "stats")
            return {"net_bytes": s["bytes_down"], "connections": s["connections"]}
        return {}


class Call:
    """A timed call plus its untimed hooks (``before``, ``metrics``, ``close``).

    ``landed``, for a call that copies data to local disk, maps the call's
    return value to the bytes it left there; ``metrics`` raises when that is
    not ``payload_bytes``, so an arm that fetched an empty or truncated object
    (a VOSpace node with no data behind it, a nested directory) is an ERROR,
    not a fast time.
    """

    def __init__(
        self,
        fn: Callable[[], Any],
        src: Source,
        *,
        payload_bytes: int,
        items: int = 1,
        cold: Sequence[Path] = (),
        tf_cold: bool = False,
        tf_stats: bool = False,
        scratch: Sequence[Path] = (),
        landed: Callable[[Any], int] | None = None,
    ) -> None:
        self.fn = fn
        self.src = src
        self.payload_bytes = payload_bytes
        self.items = items
        self.cold = list(cold)
        self.tf_cold = tf_cold
        self.tf_stats = tf_stats
        self.scratch = list(scratch)
        self.landed = landed
        self.out: Any = None

    def __call__(self) -> Any:
        self.out = self.fn()
        return self.out

    def before(self) -> None:
        if self.tf_cold:
            tfa.clear(None)
        for d in self.cold:
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)
        self.src.reset()

    def metrics(self) -> dict[str, float]:
        if self.landed is not None:
            got = self.landed(self.out)
            if got != self.payload_bytes:
                raise RuntimeError(f"{got} bytes landed, expected {self.payload_bytes}")
        m: dict[str, float] = dict(self.src.stats())
        m["payload_bytes"] = float(self.payload_bytes)
        m["items"] = float(self.items)
        if "objects_fetched" in m and self.items:
            m["cache_hit_rate"] = max(0.0, 1.0 - m["objects_fetched"] / self.items)
        elif self.src.kind == "s3" and self.payload_bytes:
            m["cache_hit_rate"] = max(0.0, 1.0 - m["net_bytes"] / self.payload_bytes)
        if self.tf_stats:
            m.update(tfa.cache_stats())
        return m

    def close(self) -> None:
        for d in self.scratch + self.cold:
            shutil.rmtree(d, ignore_errors=True)


def _dirs(tmp: Path, *names: str) -> list[Path]:
    out = []
    for n in names:
        d = tmp / n
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        out.append(d)
    return out


def _run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} exited {r.returncode}: {r.stderr.strip()[-300:]}")


def _torch(a: np.ndarray) -> Any:
    import torch

    if a.dtype.byteorder not in ("=", "|"):
        a = a.astype(a.dtype.newbyteorder("="))
    return torch.from_numpy(np.ascontiguousarray(a))


# --------------------------------------------------------------------------
# Raw transfer helpers (fsspec / s3fs / obstore / CLIs)
# --------------------------------------------------------------------------


def _http_fs() -> Any:
    import fsspec

    return fsspec.filesystem("http", skip_instance_cache=True)


def _s3_settings() -> dict[str, str | None]:
    """S3 credentials and endpoint from the standard environment variables.

    Locally ``RemoteStack`` exports MinIO's throwaway keys there; on a real
    endpoint they come from the job's own environment. Never logged.
    """
    env = os.environ
    return {
        "key": env.get("AWS_ACCESS_KEY_ID") or None,
        "secret": env.get("AWS_SECRET_ACCESS_KEY") or None,
        "region": env.get("AWS_DEFAULT_REGION") or env.get("AWS_REGION") or "us-east-1",
        "endpoint": env.get("TFH_REMOTE_S3_ENDPOINT") or None,
    }


def _s3fs(src: Source | None = None) -> Any:
    import s3fs

    if src is not None and src.kind == "pub":
        return s3fs.S3FileSystem(
            anon=True,
            client_kwargs={"region_name": PUBLIC_REGION},
            skip_instance_cache=True,
            use_listings_cache=False,
        )
    st = _s3_settings()
    kw: dict[str, Any] = {"region_name": st["region"]}
    if st["endpoint"]:
        kw["endpoint_url"] = st["endpoint"]
    return s3fs.S3FileSystem(
        key=st["key"],
        secret=st["secret"],
        client_kwargs=kw,
        skip_instance_cache=True,
        use_listings_cache=False,
    )


def _obstore(src: Source | None = None, rel: str = "") -> Any:
    from obstore.store import S3Store

    if src is not None and src.kind == "pub":
        return S3Store(src.store_bucket(rel), region=PUBLIC_REGION, skip_signature=True)
    st = _s3_settings()
    kw: dict[str, Any] = {"region": st["region"]}
    if st["key"]:
        kw["access_key_id"] = st["key"]
        kw["secret_access_key"] = st["secret"]
    if st["endpoint"]:
        kw["endpoint"] = st["endpoint"]
        if st["endpoint"].startswith("http://"):
            kw["client_options"] = {"allow_http": True}
    return S3Store(_env("TFH_REMOTE_S3_BUCKET"), **kw)


def _anonymous(fn: Callable[[], Any]) -> Callable[[], Any]:
    """Run a torchfits call with unsigned S3 requests (its obstore backend reads
    the standard AWS variables), restoring the environment afterwards."""

    def call() -> Any:
        saved = {k: os.environ.get(k) for k in ("AWS_SKIP_SIGNATURE", "AWS_REGION")}
        os.environ["AWS_SKIP_SIGNATURE"] = "true"
        os.environ["AWS_REGION"] = PUBLIC_REGION
        try:
            return fn()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    return call


def _get(src: Source, rels: Sequence[str], dest: Path) -> list[Path]:
    """Stage files with fsspec (HTTP) or s3fs (S3): one concurrent batch."""
    outs = [dest / Path(r).name for r in rels]
    if src.kind == "http":
        _http_fs().get([src.url(r) for r in rels], [str(o) for o in outs])
    else:
        _s3fs(src).get([src.key(r) for r in rels], [str(o) for o in outs])
    return outs


def _fsspec_open_kwargs(src: Source) -> dict[str, Any]:
    if src.kind == "pub":
        return {
            "fsspec_kwargs": {
                "anon": True,
                "client_kwargs": {"region_name": PUBLIC_REGION},
            }
        }
    if src.kind == "s3":
        st = _s3_settings()
        ck: dict[str, Any] = {"region_name": st["region"]}
        if st["endpoint"]:
            ck["endpoint_url"] = st["endpoint"]
        return {
            "fsspec_kwargs": {
                "key": st["key"],
                "secret": st["secret"],
                "client_kwargs": ck,
            }
        }
    return {}


def _astropy_open(src: Source, rel: str) -> Any:
    from astropy.io import fits

    return fits.open(
        src.url(rel), use_fsspec=True, lazy_load_hdus=True, **_fsspec_open_kwargs(src)
    )


def _astropy_name(kind: str) -> str:
    return "astropy_fsspec_s3" if kind in ("s3", "pub") else "astropy_fsspec"


def _raw_arm_name(kind: str) -> str:
    return "s3fs" if kind in ("s3", "pub") else "fsspec"


def _astropy_arm(src: Source) -> str:
    return _astropy_name(src.kind)


def _raw_arm(src: Source) -> str:
    return _raw_arm_name(src.kind)


# --------------------------------------------------------------------------
# Case builders. Each returns {arm: factory}.
# --------------------------------------------------------------------------


def _fetch_one(kind: str, name: str) -> dict[str, Factory]:
    """Single large file -> local file (cold every call)."""

    def tf(_d: Path, t: Path) -> Call:
        src = Source(kind)
        rel = entry(name)["path"]
        url = src.url(rel)
        tfa.require_source(url)
        (cache,) = _dirs(t, "cache")
        tfa.use_cache_dir(cache)
        fetch = lambda: tfa.fetch(url, cache)  # noqa: E731
        return Call(
            _anonymous(fetch) if kind == "pub" else fetch,
            src,
            payload_bytes=entry(name)["bytes"],
            cold=[cache],
            tf_cold=True,
            tf_stats=True,
            landed=lambda out: Path(out).stat().st_size,
        )

    def raw(arm: str, how: Callable[[Source, str, Path], None]) -> Factory:
        def factory(_d: Path, t: Path) -> Call:
            # The lane's environment first: without it no arm runs, whatever
            # tools this host has.
            src = Source(kind)
            rel = entry(name)["path"]
            tools.require(arm)
            (dest,) = _dirs(t, "dest")
            out = dest / Path(rel).name
            return Call(
                lambda: how(src, rel, out),
                src,
                payload_bytes=entry(name)["bytes"],
                cold=[dest],
                landed=lambda _: out.stat().st_size,
            )

        return factory

    def _fsspec(src: Source, rel: str, out: Path) -> None:
        if src.kind == "http":
            _http_fs().get_file(src.url(rel), str(out))
        else:
            _s3fs(src).get_file(src.key(rel), str(out))

    def _obs(src: Source, rel: str, out: Path) -> None:
        import obstore

        res = obstore.get(_obstore(src, rel), src.object(rel))
        with out.open("wb") as fh:
            for chunk in res.stream(min_chunk_size=8 << 20):
                fh.write(chunk)

    def _s5(src: Source, rel: str, out: Path) -> None:
        _run(["s5cmd", *src.endpoint_args(), "cp", src.url(rel), str(out)])

    def _aws(src: Source, rel: str, out: Path) -> None:
        extra = ["--region", PUBLIC_REGION] if src.kind == "pub" else []
        _run(
            [
                "aws",
                "s3",
                "cp",
                "--only-show-errors",
                *src.endpoint_args(),
                *extra,
                src.url(rel),
                str(out),
            ]
        )

    def _rclone(src: Source, rel: str, out: Path) -> None:
        if src.kind == "http":
            _run(["rclone", "-q", "copyurl", src.url(rel), str(out)])
        else:
            _run(["rclone", "-q", "copyto", f"tfhs3:{src.key(rel)}", str(out)])

    def _vcp(src: Source, rel: str, out: Path) -> None:
        _run(["vcp", src.url(rel), str(out)])

    def _vosc(src: Source, rel: str, out: Path) -> None:
        import vos

        vos.Client().copy(src.url(rel), str(out))

    impls: dict[str, Factory] = {"torchfits": tf}
    if kind == "vos":
        # CANFAR only; unverified until the first real-endpoint run.
        impls["vcp"] = raw("vcp", _vcp)
        impls["vos_client"] = raw("vos_client", _vosc)
        return impls
    impls[_raw_arm_name(kind)] = raw(_raw_arm_name(kind), _fsspec)
    if kind != "pub":  # rclone's remote is configured for the lane's own bucket
        impls["rclone"] = raw("rclone", _rclone)
    if kind in ("s3", "pub"):
        impls["obstore"] = raw("obstore", _obs)
        impls["s5cmd"] = raw("s5cmd", _s5)
        impls["awscli"] = raw("awscli", _aws)
    return impls


def _image_cold(
    kind: str,
    name: str,
    *,
    op: str,  # read | header | cutout
) -> dict[str, Factory]:
    """Remote image to tensor, nothing cached between calls."""

    def tf(_d: Path, t: Path) -> Call:
        src = Source(kind)
        e = entry(name)
        url = src.url(e["path"])
        tfa.require_source(url)
        (cache,) = _dirs(t, "cache")
        tfa.use_cache_dir(cache)
        hdu = int(e["hdu"])
        if op == "read":
            fn: Callable[[], Any] = lambda: tfa.read(url, hdu)  # noqa: E731
        elif op == "header":
            fn = lambda: tfa.read_header(url, 0)  # noqa: E731
        else:
            fn = lambda: tfa.cutout(url, hdu, e["cutout"])  # noqa: E731
        return Call(
            _anonymous(fn) if kind == "pub" else fn,
            src,
            payload_bytes=_payload(e, op),
            cold=[cache],
            tf_cold=True,
            tf_stats=True,
        )

    def ap(_d: Path, t: Path) -> Call:
        src = Source(kind)
        tools.require(_astropy_arm(src))
        e = entry(name)
        hdu = int(e["hdu"])

        def call() -> Any:
            with _astropy_open(src, e["path"]) as hdul:
                if op == "header":
                    return hdul[0].header
                if op == "cutout":
                    x1, y1, x2, y2 = e["cutout"]
                    return _torch(np.asarray(hdul[hdu].section[y1:y2, x1:x2]))
                return _torch(np.asarray(hdul[hdu].data))

        return Call(call, src, payload_bytes=_payload(e, op))

    def staged(_d: Path, t: Path) -> Call:
        tools.require("fitsio_staged")
        src = Source(kind)
        tools.require(_raw_arm(src))
        e = entry(name)
        hdu = int(e["hdu"])
        (dest,) = _dirs(t, "dest")

        def call() -> Any:
            import fitsio

            (p,) = _get(src, [e["path"]], dest)
            if op == "header":
                return fitsio.read_header(str(p), ext=0)
            if op == "cutout":
                x1, y1, x2, y2 = e["cutout"]
                with fitsio.FITS(str(p)) as f:
                    return _torch(f[hdu][y1:y2, x1:x2])
            return _torch(fitsio.read(str(p), ext=hdu))

        return Call(call, src, payload_bytes=_payload(e, op), cold=[dest])

    impls: dict[str, Factory] = {"torchfits": tf, _astropy_name(kind): ap}
    if op == "header":

        def raw(_d: Path, t: Path) -> Call:
            src = Source(kind)
            tools.require(_raw_arm(src))
            e = entry(name)
            http = src.kind == "http"
            path = src.url(e["path"]) if http else src.key(e["path"])

            def call() -> Any:
                # A new client per call, as every other cold arm: one built
                # here once kept its connection warm across rounds, so the
                # cold header compared a warm s3fs request with a cold
                # torchfits one (3x on public S3).
                fs = _http_fs() if http else _s3fs(src)
                # Keywords: s3fs takes version_id before start/end, so
                # positional (0, 2880) read from byte 2880 to the end.
                return fs.cat_file(path, start=0, end=2880)

            return Call(call, src, payload_bytes=2880)

        impls[_raw_arm_name(kind)] = raw
    impls["fitsio_staged"] = staged
    return impls


def _payload(e: dict[str, Any], op: str) -> int:
    if op == "header":
        return 2880
    if op == "cutout":
        x1, y1, x2, y2 = e["cutout"]
        itemsize = e.get("itemsize", 2 if "rice" in e["path"] else 4)
        return (x2 - x1) * (y2 - y1) * int(itemsize)
    return int(e["bytes"])


def _image_warm(kind: str, name: str, *, op: str) -> dict[str, Factory]:
    """The same image task with the data already local (cache or staged copy)."""

    def tf(_d: Path, t: Path) -> Call:
        src = Source(kind)
        e = entry(name)
        url = src.url(e["path"])
        tfa.require_source(url)
        (cache,) = _dirs(t, "cache")
        tfa.use_cache_dir(cache)
        hdu = int(e["hdu"])
        if op == "cutout":
            fn: Callable[[], Any] = lambda: tfa.cutout(url, hdu, e["cutout"])  # noqa: E731
        else:
            fn = lambda: tfa.read(tfa.fetch(url, cache), hdu)  # noqa: E731
        fn()  # fill the cache
        return Call(
            fn, src, payload_bytes=_payload(e, op), scratch=[cache], tf_stats=True
        )

    def local(arm: str) -> Factory:
        def factory(_d: Path, t: Path) -> Call:
            src = Source(kind)
            tools.require(arm)
            tools.require(_raw_arm(src))
            e = entry(name)
            hdu = int(e["hdu"])
            (dest,) = _dirs(t, "dest")
            (p,) = _get(src, [e["path"]], dest)

            def call() -> Any:
                if arm == "fitsio_staged":
                    import fitsio

                    if op == "cutout":
                        x1, y1, x2, y2 = e["cutout"]
                        with fitsio.FITS(str(p)) as f:
                            return _torch(f[hdu][y1:y2, x1:x2])
                    return _torch(fitsio.read(str(p), ext=hdu))
                from astropy.io import fits

                with fits.open(p) as hdul:
                    if op == "cutout":
                        x1, y1, x2, y2 = e["cutout"]
                        return _torch(np.asarray(hdul[hdu].section[y1:y2, x1:x2]))
                    return _torch(np.asarray(hdul[hdu].data))

            return Call(call, src, payload_bytes=_payload(e, op), scratch=[dest])

        return factory

    return {
        "torchfits": tf,
        "astropy_staged": local("astropy_staged"),
        "fitsio_staged": local("fitsio_staged"),
    }


def _table_case(kind: str, *, op: str, warm: bool = False) -> dict[str, Factory]:
    """Remote table: row window, column projection or where=."""

    def spec() -> tuple[dict[str, Any], dict[str, Any]]:
        e = entry("table")
        kw: dict[str, Any] = {}
        if op == "row_slice":
            kw["rows"] = e["rows"]
        elif op == "projection":
            kw["columns"] = e["columns"]
        else:
            col, cmp, val = e["where"]
            kw["columns"] = [col]
            kw["where"] = f"{col} {cmp} {val}"
        return e, kw

    def payload(e: dict[str, Any]) -> int:
        if op == "row_slice":
            return int(e["rows"][1]) * 45  # NAXIS1 of the fixture table
        if op == "projection":
            return int(e["nrows"]) * 12  # RA (8) + MAG (4)
        return int(e["nrows"]) * 4

    def tf(_d: Path, t: Path) -> Call:
        src = Source(kind)
        e, kw = spec()
        url = src.url(e["path"])
        tfa.require_source(url)
        (cache,) = _dirs(t, "cache")
        tfa.use_cache_dir(cache)
        if warm:

            def fn() -> Any:
                return tfa.read_table(tfa.fetch(url, cache), int(e["hdu"]), **kw)

            fn()  # fill the cache
            return Call(
                fn, src, payload_bytes=payload(e), scratch=[cache], tf_stats=True
            )
        return Call(
            lambda: tfa.read_table(url, int(e["hdu"]), **kw),
            src,
            payload_bytes=payload(e),
            cold=[cache],
            tf_cold=True,
            tf_stats=True,
        )

    def _np(data: Any, e: dict[str, Any]) -> Any:
        if op == "row_slice":
            start, n = e["rows"]
            rec = np.asarray(data[start - 1 : start - 1 + n])
            return {
                c: _torch(np.asarray(rec[c]))
                for c in rec.dtype.names
                if rec[c].dtype.kind not in "SU"
            }
        if op == "projection":
            return {c: _torch(np.asarray(data[c])) for c in e["columns"]}
        col, cmp, val = e["where"]
        v = np.asarray(data[col])
        return _torch(v[v > val] if cmp == ">" else v[v < val])

    def ap(_d: Path, t: Path) -> Call:
        src = Source(kind)
        arm = "astropy_staged" if warm else _astropy_arm(src)
        tools.require(arm)
        e, _ = spec()
        if warm:
            tools.require(_raw_arm(src))
            (dest,) = _dirs(t, "dest")
            (p,) = _get(src, [e["path"]], dest)

            def call() -> Any:
                from astropy.io import fits

                with fits.open(p) as hdul:
                    return _np(hdul[1].data, e)

            return Call(call, src, payload_bytes=payload(e), scratch=[dest])

        def cold_call() -> Any:
            with _astropy_open(src, e["path"]) as hdul:
                return _np(hdul[1].data, e)

        return Call(cold_call, src, payload_bytes=payload(e))

    def fi(_d: Path, t: Path) -> Call:
        tools.require("fitsio_staged")
        src = Source(kind)
        tools.require(_raw_arm(src))
        e, _ = spec()
        (dest,) = _dirs(t, "dest")

        def read(p: Path) -> Any:
            import fitsio

            if op == "row_slice":
                start, n = e["rows"]
                rec = fitsio.read(str(p), ext=1, rows=range(start - 1, start - 1 + n))
                return {
                    c: _torch(np.asarray(rec[c]))
                    for c in rec.dtype.names
                    if rec[c].dtype.kind not in "SU"
                }
            if op == "projection":
                rec = fitsio.read(str(p), ext=1, columns=e["columns"])
                return {c: _torch(np.asarray(rec[c])) for c in e["columns"]}
            col, cmp, val = e["where"]
            v = np.asarray(fitsio.read(str(p), ext=1, columns=[col])[col])
            return _torch(v[v > val] if cmp == ">" else v[v < val])

        if warm:
            (p,) = _get(src, [e["path"]], dest)
            return Call(lambda: read(p), src, payload_bytes=payload(e), scratch=[dest])

        def call() -> Any:
            (p,) = _get(src, [e["path"]], dest)
            return read(p)

        return Call(call, src, payload_bytes=payload(e), cold=[dest])

    ap_name = "astropy_staged" if warm else _astropy_name(kind)
    return {"torchfits": tf, ap_name: ap, "fitsio_staged": fi}


def _small_rels() -> list[str]:
    e = entry("small")
    return [f"{e['path']}/{n}" for n in e["names"]]


def _fetch_many(kind: str) -> dict[str, Factory]:
    """Many small files -> a local directory (cold every call)."""

    def size() -> int:
        return int(entry("small")["bytes"])

    def tf(_d: Path, t: Path) -> Call:
        src = Source(kind)
        rels = _small_rels()
        urls = [src.url(r) for r in rels]
        tfa.require_source(urls[0])
        (cache,) = _dirs(t, "cache")
        tfa.use_cache_dir(cache)
        return Call(
            lambda: tfa.fetch_many(urls, cache),
            src,
            payload_bytes=size(),
            items=len(urls),
            cold=[cache],
            tf_cold=True,
            tf_stats=True,
            landed=lambda out: sum(Path(p).stat().st_size for p in out),
        )

    def raw(arm: str, how: Callable[[Source, list[str], Path], None]) -> Factory:
        def factory(_d: Path, t: Path) -> Call:
            src = Source(kind)
            rels = _small_rels()
            tools.require(arm)
            (dest,) = _dirs(t, "dest")
            return Call(
                lambda: how(src, rels, dest),
                src,
                payload_bytes=size(),
                items=len(rels),
                cold=[dest],
                # top level only: a copy that nests the directory lands nothing
                landed=lambda _: sum(
                    p.stat().st_size for p in dest.iterdir() if p.is_file()
                ),
            )

        return factory

    def _fs(src: Source, rels: list[str], dest: Path) -> None:
        _get(src, rels, dest)

    def _obs(src: Source, rels: list[str], dest: Path) -> None:
        import obstore

        store = _obstore(src, rels[0])

        def one(rel: str) -> None:
            (dest / Path(rel).name).write_bytes(
                bytes(obstore.get(store, src.object(rel)).bytes())
            )

        with ThreadPoolExecutor(16) as ex:
            list(ex.map(one, rels))

    prefix = "small"  # the manifest's directory for the stamps

    def _s5(src: Source, rels: list[str], dest: Path) -> None:
        _run(
            [
                "s5cmd",
                *src.endpoint_args(),
                "cp",
                src.url(prefix) + "/*",
                str(dest) + "/",
            ]
        )

    def _aws(src: Source, rels: list[str], dest: Path) -> None:
        _run(
            [
                "aws",
                "s3",
                "cp",
                "--recursive",
                "--only-show-errors",
                src.url(prefix),
                str(dest),
            ]
        )

    def _rclone(src: Source, rels: list[str], dest: Path) -> None:
        if src.kind == "http":
            _run(
                [
                    "rclone",
                    "-q",
                    "copy",
                    "--http-url",
                    src.base,
                    f":http:{prefix}",
                    str(dest),
                ]
            )
        else:
            _run(["rclone", "-q", "copy", f"tfhs3:{src.key(prefix)}", str(dest)])

    def _vcp(src: Source, rels: list[str], dest: Path) -> None:
        _run(["vcp", f"{src.base}/{prefix}/*", f"{dest}/"])

    def _vosc(src: Source, rels: list[str], dest: Path) -> None:
        import vos

        client = vos.Client()
        with ThreadPoolExecutor(8) as ex:
            list(
                ex.map(
                    lambda r: client.copy(src.url(r), str(dest / Path(r).name)), rels
                )
            )

    impls: dict[str, Factory] = {"torchfits": tf}
    if kind == "vos":
        # CANFAR only; unverified until the first real-endpoint run.
        impls["vcp"] = raw("vcp", _vcp)
        impls["vos_client"] = raw("vos_client", _vosc)
        return impls
    impls[_raw_arm_name(kind)] = raw(_raw_arm_name(kind), _fs)
    impls["rclone"] = raw("rclone", _rclone)
    if kind == "s3":
        impls["obstore"] = raw("obstore", _obs)
        impls["s5cmd"] = raw("s5cmd", _s5)
        impls["awscli"] = raw("awscli", _aws)
    return impls


def _stage_dir(which: str) -> dict[str, Factory]:
    """A filesystem directory ($PROJECT stand-in) -> node-local scratch."""

    def src_dir() -> Path:
        if which == "small":
            return data_dir() / entry("small")["path"]
        d = data_dir().parent / f".{data_dir().name}-large"
        if not d.is_dir():
            d.mkdir(parents=True, exist_ok=True)
            for name in ("big_f32", "big_rice", "mef", "table"):
                p = data_dir() / entry(name)["path"]
                os.link(p, d / p.name) if not (d / p.name).exists() else None
        return d

    def size(d: Path) -> int:
        return sum(p.stat().st_size for p in d.iterdir() if p.is_file())

    def arm(name: str, how: Callable[[Path, Path], None]) -> Factory:
        def factory(_d: Path, t: Path) -> Call:
            if name != "torchfits":
                tools.require(name)
            s = src_dir()
            (dest,) = _dirs(t, "dest")
            if name == "torchfits":
                tfa.require_source(str(s))
                if not tfa.has_stage():
                    raise SkipArm("torchfits.stage is not in this subject yet")
            n = sum(1 for p in s.iterdir() if p.is_file())
            return Call(
                lambda: how(s, dest / "out"),
                Source("fs"),
                payload_bytes=size(s),
                items=n,
                cold=[dest],
                tf_cold=name == "torchfits",
            )

        return factory

    return {
        "torchfits": arm("torchfits", lambda s, d: tfa.stage_dir(s, d)),
        "cp": arm("cp", lambda s, d: _run(["cp", "-r", str(s), str(d)])),
        "rsync": arm(
            "rsync",
            lambda s, d: _run(["rsync", "-a", "--whole-file", f"{s}/", f"{d}/"]),
        ),
        "shutil": arm("shutil", lambda s, d: shutil.copytree(s, d) and None),
    }


def _loader(kind: str, *, mode: str) -> dict[str, Factory]:
    """DataLoader over the remote stamps: first batch cold, epoch cold or warm."""
    batch_size = 16

    def make_loader(ds: Any) -> Any:
        from torch.utils.data import DataLoader

        return DataLoader(ds, batch_size=batch_size, num_workers=0)

    def consume(loader: Any) -> int:
        if mode == "first_batch":
            next(iter(loader))
            return 1
        n = 0
        for _ in loader:
            n += 1
        return n

    def n_items() -> int:
        return batch_size if mode == "first_batch" else len(_small_rels())

    def payload() -> int:
        e = entry("small")
        return int(e["bytes"]) * n_items() // len(e["names"])

    def tf(_d: Path, t: Path) -> Call:
        src = Source(kind)
        urls = [src.url(r) for r in _small_rels()]
        tfa.require_source(urls[0])
        (cache,) = _dirs(t, "cache")
        tfa.use_cache_dir(cache)

        def call() -> int:
            return consume(make_loader(tfa.image_dataset(urls, cache)))

        if mode == "epoch_warm":
            call()
            return Call(
                call,
                src,
                payload_bytes=payload(),
                items=n_items(),
                scratch=[cache],
                tf_stats=True,
            )
        return Call(
            call,
            src,
            payload_bytes=payload(),
            items=n_items(),
            cold=[cache],
            tf_cold=True,
            tf_stats=True,
        )

    def _paths_dataset(paths: list[str], read: Callable[[str], np.ndarray]) -> Any:
        from torch.utils.data import Dataset

        class _DS(Dataset):  # type: ignore[type-arg]
            def __len__(self) -> int:
                return len(paths)

            def __getitem__(self, i: int) -> Any:
                return _torch(read(paths[i]))[None]

        return _DS()

    def ap(_d: Path, t: Path) -> Call:
        src = Source(kind)
        if mode == "epoch_warm":
            tools.require("astropy_staged")
            tools.require(_raw_arm(src))
            (dest,) = _dirs(t, "dest")
            paths = [str(p) for p in _get(src, _small_rels(), dest)]

            def read_local(p: str) -> np.ndarray:
                from astropy.io import fits

                return np.asarray(fits.getdata(p, 0))

            return Call(
                lambda: consume(make_loader(_paths_dataset(paths, read_local))),
                src,
                payload_bytes=payload(),
                items=n_items(),
                scratch=[dest],
            )
        tools.require(_astropy_arm(src))
        rels = _small_rels()

        def read_remote(rel: str) -> np.ndarray:
            with _astropy_open(src, rel) as hdul:
                return np.asarray(hdul[0].data)

        return Call(
            lambda: consume(make_loader(_paths_dataset(rels, read_remote))),
            src,
            payload_bytes=payload(),
            items=n_items(),
        )

    def staged(stager: str) -> Factory:
        """Stage everything first (fsspec/s3fs or s5cmd), then fitsio locally."""

        def factory(_d: Path, t: Path) -> Call:
            tools.require("fitsio_staged")
            src = Source(kind)
            tools.require(stager)
            (dest,) = _dirs(t, "dest")
            rels = _small_rels()

            def stage() -> list[str]:
                if stager == "s5cmd":
                    prefix = entry("small")["path"]
                    _run(
                        [
                            "s5cmd",
                            *src.endpoint_args(),
                            "cp",
                            src.url(prefix) + "/*",
                            str(dest) + "/",
                        ]
                    )
                    return [str(dest / Path(r).name) for r in rels]
                return [str(p) for p in _get(src, rels, dest)]

            def read_local(p: str) -> np.ndarray:
                import fitsio

                return fitsio.read(p, ext=0)

            if mode == "epoch_warm":
                paths = stage()
                return Call(
                    lambda: consume(make_loader(_paths_dataset(paths, read_local))),
                    src,
                    payload_bytes=payload(),
                    items=n_items(),
                    scratch=[dest],
                )
            return Call(
                lambda: consume(make_loader(_paths_dataset(stage(), read_local))),
                src,
                payload_bytes=payload(),
                items=n_items(),
                cold=[dest],
            )

        return factory

    ap_name = "astropy_staged" if mode == "epoch_warm" else _astropy_name(kind)
    impls: dict[str, Factory] = {
        "torchfits": tf,
        ap_name: ap,
        "fitsio_staged": staged(_raw_arm_name(kind)),
    }
    if kind == "s3" and mode != "epoch_warm":
        impls["s5cmd"] = staged("s5cmd")
    return impls


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------


def _c(case_id: str, operation: str, impls: dict[str, Factory], label: str) -> Case:
    return Case(case_id, "remote", operation, "", impls, R, label)


REMOTE_CASES: list[Case] = [
    # -- HTTP(S) archive -------------------------------------------------------
    _c(
        "http_header_cold",
        "first_byte",
        _image_cold("http", "big_f32", op="header"),
        "time to first header of a 16 MB image, cold",
    ),
    _c(
        "http_fetch_large_cold",
        "fetch",
        _fetch_one("http", "big_f32"),
        "fetch one 16 MB image to local disk, cold",
    ),
    _c(
        "http_read_large_cold",
        "read_full",
        _image_cold("http", "big_f32", op="read"),
        "read a 16 MB image to a tensor, cold",
    ),
    _c(
        "http_read_large_warm",
        "read_full",
        _image_warm("http", "big_f32", op="read"),
        "read the 16 MB image again, warm cache / staged copy",
    ),
    _c(
        "http_mef_ext_cold",
        "read_full",
        _image_cold("http", "mef", op="read"),
        "read one extension of an 8 MB MEF, cold",
    ),
    _c(
        "http_cutout_plain_cold",
        "cutout",
        _image_cold("http", "big_f32", op="cutout"),
        "256x256 cutout of an uncompressed 2048x2048 image, cold",
    ),
    _c(
        "http_cutout_rice_cold",
        "cutout",
        _image_cold("http", "big_rice", op="cutout"),
        "256x256 cutout of a RICE 4096x4096 image, cold",
    ),
    _c(
        "http_cutout_rice_warm",
        "cutout",
        _image_warm("http", "big_rice", op="cutout"),
        "the RICE cutout again, warm cache / staged copy",
    ),
    _c(
        "http_table_rows_cold",
        "row_slice",
        _table_case("http", op="row_slice"),
        "10k-row window of a 400k-row table, cold",
    ),
    _c(
        "http_table_columns_cold",
        "projection",
        _table_case("http", op="projection"),
        "2 of 8 columns of a 400k-row table, cold",
    ),
    _c(
        "http_table_where_cold",
        "where",
        _table_case("http", op="where"),
        "where MAG > 25.5 on a 400k-row table, cold",
    ),
    _c(
        "http_table_columns_warm",
        "projection",
        _table_case("http", op="projection", warm=True),
        "2 of 8 columns, warm cache / staged copy",
    ),
    _c(
        "http_small_files_cold",
        "fetch_many",
        _fetch_many("http"),
        "fetch 128 small files to local disk, cold",
    ),
    _c(
        "http_loader_first_batch_cold",
        "first_batch",
        _loader("http", mode="first_batch"),
        "DataLoader time to first batch (16 of 128 remote files), cold",
    ),
    _c(
        "http_loader_epoch_cold",
        "epoch",
        _loader("http", mode="epoch_cold"),
        "DataLoader epoch over 128 remote files, cold cache",
    ),
    _c(
        "http_loader_epoch_warm",
        "epoch",
        _loader("http", mode="epoch_warm"),
        "DataLoader epoch over 128 remote files, warm cache",
    ),
    # -- S3-compatible object store (MinIO behind the throttling proxy) --------
    _c(
        "s3_fetch_large_cold",
        "fetch",
        _fetch_one("s3", "big_f32"),
        "fetch one 16 MB object to local disk, cold",
    ),
    _c(
        "s3_read_large_cold",
        "read_full",
        _image_cold("s3", "big_f32", op="read"),
        "read a 16 MB image object to a tensor, cold",
    ),
    _c(
        "s3_cutout_rice_cold",
        "cutout",
        _image_cold("s3", "big_rice", op="cutout"),
        "256x256 cutout of a RICE 4096x4096 object, cold",
    ),
    _c(
        "s3_table_columns_cold",
        "projection",
        _table_case("s3", op="projection"),
        "2 of 8 columns of a 400k-row table object, cold",
    ),
    _c(
        "s3_small_files_cold",
        "fetch_many",
        _fetch_many("s3"),
        "fetch 128 small objects to local disk, cold",
    ),
    _c(
        "s3_loader_epoch_cold",
        "epoch",
        _loader("s3", mode="epoch_cold"),
        "DataLoader epoch over 128 objects, cold cache",
    ),
    _c(
        "s3_loader_epoch_warm",
        "epoch",
        _loader("s3", mode="epoch_warm"),
        "DataLoader epoch over 128 objects, warm cache",
    ),
    # -- public archive files in AWS open-data buckets (TFH_REMOTE_PUBLIC=1) ----
    _c(
        "pub_header_cold",
        "first_byte",
        _image_cold("pub", "hst_drc", op="header"),
        "primary header of a 224 MB public HST image, cold, anonymous S3",
    ),
    _c(
        "pub_cutout_cold",
        "cutout",
        _image_cold("pub", "hst_drc", op="cutout"),
        "256x256 cutout of a public HST image (4420x4224 float32), cold",
    ),
    _c(
        "pub_cutout_rice_cold",
        "cutout",
        _image_cold("pub", "ps1_rice", op="cutout"),
        "256x256 cutout of a public RICE Pan-STARRS stack (6240x6243), cold",
    ),
    _c(
        "pub_read_cold",
        "read",
        _image_cold("pub", "hst_drc", op="read"),
        "read the 75 MB SCI image of a public HST file, cold",
    ),
    _c(
        "pub_fetch_cold",
        "fetch",
        _fetch_one("pub", "ps1_rice"),
        "fetch one 68 MB public Pan-STARRS stack to local disk, cold",
    ),
    # -- CANFAR VOSpace (real endpoint only: TFH_REMOTE_VOS) -------------------
    _c(
        "vos_fetch_large_cold",
        "fetch",
        _fetch_one("vos", "big_f32"),
        "fetch one 16 MB image from VOSpace, cold",
    ),
    _c(
        "vos_small_files_cold",
        "fetch_many",
        _fetch_many("vos"),
        "fetch 128 small files from VOSpace, cold",
    ),
    # -- shared filesystem -> node-local scratch ($PROJECT -> $SLURM_TMPDIR) ---
    _c(
        "fs_stage_small_files",
        "stage",
        _stage_dir("small"),
        "stage a directory of 128 small files",
    ),
    _c(
        "fs_stage_large_files",
        "stage",
        _stage_dir("large"),
        "stage a directory of 4 large files (~55 MB)",
    ),
]


def describe() -> list[dict[str, str]]:
    """Case id, label and arms, for docs and ``--list``."""
    return [
        {
            "case_id": c.case_id,
            "operation": c.operation,
            "label": c.label,
            "arms": ", ".join(c.impls),
        }
        for c in REMOTE_CASES
    ]
