"""The corpus manifest is the contract: validate it without touching the network."""

from __future__ import annotations

import http.client
import json
import re
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import corpus  # noqa: E402

MANIFEST = json.loads(corpus.MANIFEST_PATH.read_text(encoding="utf-8"))
SOURCES = corpus.sources(tier="full")
BY_ID = {source["id"]: source for source in SOURCES}

# Reads only this repository; runs without a torchfits subject.
pytestmark = pytest.mark.independent

HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _local_samples_present() -> bool:
    """Whether the CFHT samples the manifest points at have been fetched.

    They are gitignored, so a fresh clone (CI, a CANFAR verify session) has the
    manifest but not the files. The manifest checks below still apply there;
    only the assertions that need the bytes are conditional.
    """
    return any(
        corpus.source_path(source).is_file()
        for source in SOURCES
        if source["kind"] == "local"
    )


def test_manifest_ids_are_unique_and_complete() -> None:
    assert MANIFEST["version"] == 1
    assert MANIFEST["root"] == "benchmarks_data/corpus"
    assert len(BY_ID) == len(SOURCES)
    for source in SOURCES:
        assert source["id"]
        assert source["tier"] in {"ci", "full"}
        assert source["archive"]
        assert source["family"]
        assert source["license"]
        if source["kind"] == "https":
            assert source["url"].startswith("https://")
            assert source["filename"]
        elif source["kind"] == "local":
            assert source["path"]
            if _local_samples_present():
                assert (ROOT / source["path"]).is_file(), source["path"]
        elif source["kind"] == "astropy":
            assert source["glob"]
        elif source["kind"] == "synthetic":
            from benchmarks.corpus.synthetic import GENERATORS

            assert source["synthetic"] is True
            assert source["generator"] in GENERATORS, source["generator"]
            assert source["filename"] and source["layout_of"]
            assert source["sha256"] is None  # bytes depend on astropy's version
        else:  # pragma: no cover - guards typos in the data file
            raise AssertionError(f"unknown kind {source['kind']!r}")


def test_full_tier_covers_every_required_family() -> None:
    covered = {family for source in SOURCES for family in corpus.families(source)}
    assert set(corpus.REQUIRED_FAMILIES) <= covered


def test_full_tier_is_broad_enough() -> None:
    declared = sum(int(source.get("bytes") or 0) for source in SOURCES)
    assert declared >= 10 * 1024**3, "full corpus should declare at least 10 GB"
    archives = {source["archive"] for source in SOURCES}
    assert len(archives) >= 3, archives
    assert any("SDSS" in archive for archive in archives)
    assert any("MAST" in archive for archive in archives)
    assert any("CFHT" in archive for archive in archives)


def test_ci_tier_stays_small_and_offline_friendly() -> None:
    ci = corpus.sources(tier="ci")
    assert ci, "the ci tier must not be empty"
    assert all(source["tier"] == "ci" for source in ci)
    remote_bytes = sum(
        int(source.get("bytes") or 0) for source in ci if source["kind"] == "https"
    )
    assert remote_bytes <= 50 * 1024**2, remote_bytes
    assert any(source["kind"] == "astropy" for source in ci)


def test_mission_layouts_are_covered_real_or_synthetic() -> None:
    """Each mission layout has a real file or a marked stand-in."""
    covered = " ".join(
        f"{s['id']} {s.get('layout_of', '')} {s['archive']}" for s in SOURCES
    ).lower()
    for needle in ("hst", "jwst", "sdss", "gaia", "chandra", "xmm", "fermi", "uvfits", "fpack"):
        assert needle in covered, needle
    families = {f for s in SOURCES for f in corpus.families(s)}
    assert {"events", "random_groups", "compressed_table"} <= families
    real_https = [s for s in SOURCES if s["kind"] == "https"]
    assert all(s.get("sha256") or s["tier"] == "full" for s in real_https)


def test_declared_hashes_are_well_formed_when_present() -> None:
    for source in SOURCES:
        digest = source.get("sha256")
        if digest is not None:
            assert HEX64.match(digest), (source["id"], digest)


def test_astropy_corpus_resolves_from_the_installed_package() -> None:
    source = BY_ID["astropy_fits_corpus"]
    files = corpus.source_files(source)
    assert files, "astropy ships its FITS regression corpus"
    assert all(path.is_file() for path in files)
    assert corpus.source_available(source)


def test_local_cfht_sources_point_at_real_files() -> None:
    local = [source for source in SOURCES if source["kind"] == "local"]
    assert len(local) >= 10
    if not _local_samples_present():
        pytest.skip("CFHT samples are not fetched; run scripts/fetch_cfht_megacam_sample.sh")
    for source in local:
        path = corpus.source_path(source)
        assert path.is_file()
        assert path.stat().st_size == source["bytes"]


def test_iter_corpus_skips_missing_remote_files(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = list(corpus.iter_corpus(tier="full"))
    for source, path in seen:
        assert source["id"]
        assert path.is_file()


def test_missing_reports_only_absent_sources() -> None:
    absent = corpus.missing(tier="full")
    for source in absent:
        assert not corpus.source_available(source)


def test_fetcher_lists_without_network(capsys: pytest.CaptureFixture[str]) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import fetch_corpus

    assert fetch_corpus.main(["--tier", "ci", "--list"]) == 0
    out = capsys.readouterr().out
    assert "sdss_spec_0266_51630_0001" in out
    assert "astropy_fits_corpus" in out


def test_summary_reports_tiers_and_archives() -> None:
    summary = corpus.summary(tier="full")
    assert summary["sources"] == len(SOURCES)
    assert summary["tier"] == "full"
    assert "image" in summary["families"]
    assert summary["declared_bytes"] >= 10 * 1024**3


def test_corrupt_download_is_neither_kept_nor_recorded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A body whose sha256 is wrong must not land in place or in the manifest."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import fetch_corpus

    body = tmp_path / "served.fits"
    body.write_bytes(b"not the file the manifest describes")
    source = {
        "id": "fake_source",
        "kind": "https",
        "tier": "ci",
        "family": "image",
        "archive": "test",
        "filename": "fake.fits",
        "url": body.as_uri(),
        "bytes": body.stat().st_size,
        "sha256": "0" * 64,
    }
    manifest = {"sources": [dict(source)]}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setenv("TORCHFITS_CORPUS_DIR", str(tmp_path / "corpus"))
    monkeypatch.setattr(fetch_corpus, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(fetch_corpus, "load_manifest", lambda: json.loads(manifest_path.read_text()))
    monkeypatch.setattr(fetch_corpus, "sources", lambda tier: [dict(source)])

    assert fetch_corpus.main(["--update-manifest"]) == 1
    dest = tmp_path / "corpus" / "fake_source" / "fake.fits"
    assert not dest.exists()
    assert not dest.with_name("fake.fits.part").exists()
    assert json.loads(manifest_path.read_text())["sources"][0]["sha256"] == "0" * 64


def _served_source(tmp_path: Path) -> tuple[dict[str, Any], bytes]:
    body = b"SIMPLE  =                    T" + b" " * 50
    served = tmp_path / "served.fits"
    served.write_bytes(body)
    source = {
        "id": "flaky_source",
        "kind": "https",
        "tier": "ci",
        "family": "image",
        "archive": "test",
        "filename": "flaky.fits",
        "url": served.as_uri(),
        "bytes": len(body),
    }
    return source, body


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.URLError(
            TimeoutError("_ssl.c:1018: The handshake operation timed out")
        ),
        ConnectionResetError("Connection reset by peer"),
        http.client.IncompleteRead(b"", 10),
        urllib.error.HTTPError("https://x", 503, "Service Unavailable", None, None),  # type: ignore[arg-type]
    ],
    ids=["handshake-timeout", "reset", "short-body", "http-503"],
)
def test_a_transient_network_failure_is_retried(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: Exception
) -> None:
    """A TLS handshake that timed out once failed a whole CANFAR corpus lane."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import fetch_corpus

    source, body = _served_source(tmp_path)
    monkeypatch.setenv("TORCHFITS_CORPUS_DIR", str(tmp_path / "corpus"))
    monkeypatch.setattr(fetch_corpus, "sources", lambda tier: [dict(source)])
    real_urlopen = urllib.request.urlopen
    calls: list[str] = []

    def flaky_urlopen(request: Any, timeout: float) -> Any:
        calls.append(request.full_url)
        if len(calls) == 1:
            raise failure
        return real_urlopen(request, timeout=timeout)

    pauses: list[float] = []
    monkeypatch.setattr(fetch_corpus.urllib.request, "urlopen", flaky_urlopen)
    monkeypatch.setattr(fetch_corpus, "_sleep", pauses.append, raising=False)

    assert fetch_corpus.main([]) == 0
    assert (tmp_path / "corpus" / "flaky_source" / "flaky.fits").read_bytes() == body
    assert len(calls) == 2 and len(pauses) == 1


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.HTTPError("https://x", 404, "Not Found", None, None),  # type: ignore[arg-type]
        urllib.error.URLError(socket.gaierror(-2, "Name or service not known")),
    ],
    ids=["http-404", "dns"],
)
def test_a_lasting_failure_is_not_retried(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: Exception
) -> None:
    """A missing file or an unknown host fails at once: retrying only delays an
    offline run."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import fetch_corpus

    source, _ = _served_source(tmp_path)
    monkeypatch.setenv("TORCHFITS_CORPUS_DIR", str(tmp_path / "corpus"))
    monkeypatch.setattr(fetch_corpus, "sources", lambda tier: [dict(source)])
    calls: list[str] = []

    def failing_urlopen(request: Any, timeout: float) -> Any:
        calls.append(request.full_url)
        raise failure

    pauses: list[float] = []
    monkeypatch.setattr(fetch_corpus.urllib.request, "urlopen", failing_urlopen)
    monkeypatch.setattr(fetch_corpus, "_sleep", pauses.append, raising=False)

    assert fetch_corpus.main([]) == 1
    assert len(calls) == 1 and pauses == []
