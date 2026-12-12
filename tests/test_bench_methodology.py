"""The benchmark methodology: CIs, verdicts, noise floors, the gate suite.

These exercise ``benchmarks/bench_stats.py``, ``scripts/bench_compare.py``
and the ``benchmarks/ab_cases.py`` registry on synthetic runs; nothing here
times torchfits.
"""

from __future__ import annotations

import csv
import gzip
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.ab_cases import CASES, FIXTURES, suite_cases  # noqa: E402
from benchmarks.bench_stats import (  # noqa: E402
    CASE_KEY,
    NoiseFloor,
    median_ci,
    ratio_ci,
    symmetric_rel,
    verdict,
)

pytestmark = pytest.mark.independent


def _load_compare():
    spec = importlib.util.spec_from_file_location(
        "bench_compare", ROOT / "scripts" / "bench_compare.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve annotations through it
    spec.loader.exec_module(mod)
    return mod


def test_median_ci_brackets_the_median_and_narrows_with_n() -> None:
    rng = np.random.default_rng(0)
    small = rng.lognormal(0, 0.1, 20)
    large = rng.lognormal(0, 0.1, 2000)
    for x in (small, large):
        med, lo, hi = median_ci(x)
        assert lo <= med <= hi
    assert (median_ci(large)[2] - median_ci(large)[1]) < (
        median_ci(small)[2] - median_ci(small)[1]
    )


def test_paired_ratio_ci_cancels_shared_drift() -> None:
    # Both arms see the same per-round drift (x1 .. x3); B is 10 % slower.
    rng = np.random.default_rng(1)
    rounds = np.repeat(np.arange(12), 20)
    drift = np.repeat(rng.uniform(1.0, 3.0, 12), 20)
    a = drift * rng.lognormal(0, 0.01, rounds.size)
    b = 1.10 * drift * rng.lognormal(0, 0.01, rounds.size)
    paired = ratio_ci(b, a, cand_rounds=rounds, base_rounds=rounds)
    unpaired = ratio_ci(b, a)
    assert paired.method == "paired" and unpaired.method == "unpaired"
    assert paired.lo is not None and paired.hi is not None
    assert paired.lo > 1.0  # significant once drift is paired away
    assert (paired.hi - paired.lo) < (unpaired.hi - unpaired.lo)  # type: ignore[operator]


@pytest.mark.parametrize(
    ("ratio", "lo", "hi", "expected"),
    [
        (1.30, 1.20, 1.40, "loss"),
        (1.30, 0.95, 1.60, "tie"),  # not significant
        (1.03, 1.01, 1.05, "tie"),  # significant but inside the floor
        (0.70, 0.60, 0.80, "win"),
        (0.97, 0.95, 0.99, "tie"),
        (1.30, None, None, "loss"),  # no CI: the floor alone decides
    ],
)
def test_verdict_needs_effect_beyond_floor_and_a_ci_off_one(
    ratio: float, lo: float | None, hi: float | None, expected: str
) -> None:
    assert verdict(ratio, lo, hi, floor=0.05) == expected


def test_verdict_ignores_sub_timer_deltas() -> None:
    assert verdict(2.0, 1.9, 2.1, floor=0.05, abs_delta_s=5e-7, min_abs_s=1e-6) == "tie"


def test_noise_floor_is_per_platform_and_never_silently_missing(
    tmp_path: Path, monkeypatch
) -> None:
    import platform

    from benchmarks import bench_stats

    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    assert bench_stats.platform_floor_path().name == (
        "gate-noise-floor-linux-aarch64.csv"
    )
    monkeypatch.setattr(bench_stats, "BASELINES", tmp_path)
    with pytest.raises(SystemExit, match="no noise floor"):
        bench_stats.resolve_floor_arg(None)
    with pytest.raises(SystemExit, match="no noise floor"):
        bench_stats.resolve_floor_arg(tmp_path / "missing.csv")
    assert bench_stats.resolve_floor_arg(Path("none")) is None
    floor = tmp_path / "gate-noise-floor-linux-aarch64.csv"
    floor.write_text("scope,domain,case_id\n")
    assert bench_stats.resolve_floor_arg(None) == floor


def _load_scorecard():
    spec = importlib.util.spec_from_file_location(
        "scorecard", ROOT / "scripts" / "scorecard.py"
    )
    assert spec and spec.loader
    sc = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = sc
    spec.loader.exec_module(sc)
    return sc


def test_scorecard_rerender_uses_the_runs_own_host(tmp_path: Path) -> None:
    sc = _load_scorecard()
    run = tmp_path / "run"
    run.mkdir()
    header = "run_id,case_id,library,subject,status,time_s,host\n"
    (run / "results.csv").write_text(
        header + "r,c,torchfits,candidate,OK,1,Linux-aarch64\n"
    )
    assert sc.run_host(run) == ("Linux", "aarch64")
    (run / "results.csv").write_text(
        header
        + "r,c,torchfits,candidate,OK,1,Linux-aarch64\n"
        + "r,c,astropy,candidate,OK,1,Darwin-arm64\n"
    )
    with pytest.raises(SystemExit, match="one host"):
        sc.run_host(run)


def test_noise_floor_roundtrip_scopes_fallbacks_and_merge(tmp_path: Path) -> None:
    nf = NoiseFloor.empty(scale=1.0, minimum=0.0)
    k1 = ("table", "t1", "read_full", "torchfits", "default", "auto")
    k2 = ("table", "t2", "read_full", "torchfits", "default", "auto")
    nf.merge(k1, 0.04, "within")
    nf.merge(k1, 0.10, "within")
    nf.merge(k2, 0.02, "within")
    nf.merge(k1, 0.50, "across")
    path = tmp_path / "floor.csv"
    nf.write(path)
    back = NoiseFloor.load(path, scale=2.0, minimum=0.05)
    assert back.floors[("within", *k1)] == (0.10, 2)
    assert back.lookup(k1, "within") == pytest.approx(0.20)
    assert back.lookup(k1, "across") == pytest.approx(1.00)
    assert back.lookup(k2, "within") == pytest.approx(0.05)  # minimum wins
    # k2 has no cross-session floor: the across scope's domain fallback wins
    # over the within scope's exact entry.
    assert back.measured(k2, "across") == (pytest.approx(0.50), "across/domain")
    raw, src = back.measured(("table", "unseen", "x", "", "", ""), "within")
    assert src == "within/domain" and raw is not None and 0.02 <= raw <= 0.10
    assert back.measured(("image", "unseen", "x", "", "", ""), "within")[1] == (
        "within/global"
    )
    assert symmetric_rel(1.1) == pytest.approx(symmetric_rel(1 / 1.1))
    # Files written before scopes existed are cross-session floors.
    legacy = tmp_path / "legacy.csv"
    legacy.write_text(
        ",".join([*CASE_KEY, "floor_rel", "n_pairs"])
        + "\n"
        + ",".join([*k1, "0.3", "1"])
        + "\n"
    )
    assert NoiseFloor.load(legacy).floors == {("across", *k1): (0.3, 1)}


def _write_run(
    root: Path, name: str, arms: dict[tuple[str, str], dict[str, np.ndarray]]
) -> Path:
    """arms: (subject, library) -> case_id -> samples (12 rounds each)."""
    run = root / name
    run.mkdir()
    cols = ["run_id", "domain", "case_id", "operation", "library", "method", "mode"]
    cols += ["mmap_target", "subject", "status", "skip_reason", "time_s", "host"]
    with (
        (run / "results.csv").open("w", newline="") as fh,
        gzip.open(run / "samples.csv.gz", "wt", newline="") as sfh,
    ):
        w = csv.writer(fh)
        sw = csv.writer(sfh)
        w.writerow(cols)
        sw.writerow(["case_id", "subject", "library", "round", "time_s"])
        for (subject, lib), cases in arms.items():
            for case_id, x in cases.items():
                ok = x.size > 0
                w.writerow(
                    [name, "image", case_id, "read_full", lib, lib, "default", "auto"]
                    + [subject, "OK" if ok else "ERROR", "" if ok else "boom"]
                    + [float(np.median(x)) if ok else "", "Linux-x86_64"]
                )
                rounds = np.arange(x.size) % 12
                for v, r in zip(x, rounds):
                    sw.writerow([case_id, subject, lib, int(r), float(v)])
    return run


def test_compare_flags_an_injected_loss_and_passes_a_same_build_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rng = np.random.default_rng(2)

    def arm(scale: float) -> np.ndarray:
        return scale * rng.lognormal(np.log(1e-3), 0.03, 240)

    run = _write_run(
        tmp_path,
        "ab",
        {
            ("base", "torchfits"): {
                "same": arm(1.0),
                "slow": arm(1.0),
                "gone": arm(1.0),
            },
            ("cand", "torchfits"): {
                "same": arm(1.0),
                "slow": arm(1.3),
                "gone": np.array([]),
            },
            ("", "fitsio"): {"same": arm(0.5), "slow": arm(2.0), "gone": arm(1.0)},
        },
    )
    bc = _load_compare()
    out_csv = tmp_path / "v.csv"
    rc = bc.main(
        [str(run), "--base-subject", "base", "--cand-subject", "cand"]
        + ["--csv", str(out_csv), "--fail-on-loss"]
    )
    assert rc == 1
    verdicts = {r["case_id"]: r["verdict"] for r in csv.DictReader(out_csv.open())}
    assert verdicts == {"same": "tie", "slow": "loss", "gone": "error"}
    assert "FAIL" in capsys.readouterr().out

    # Peers: torchfits (cand) against the fastest other library per case.
    rc = bc.main([str(run), "--peers", "--cand-subject", "base", "--csv", str(out_csv)])
    assert rc == 0
    verdicts = {r["case_id"]: r["verdict"] for r in csv.DictReader(out_csv.open())}
    assert verdicts["same"] == "loss" and verdicts["slow"] == "win"

    # Two runs of the same build: no loss, and the floor file is written.
    run2 = _write_run(
        tmp_path,
        "ab2",
        {("base", "torchfits"): {"same": arm(1.0), "slow": arm(1.0), "gone": arm(1.0)}},
    )
    floor = tmp_path / "floor.csv"
    rc = bc.main(
        [str(run), str(run2), "--base-subject", "base", "--cand-subject", "base"]
        + ["--fail-on-loss", "--write-noise-floor", str(floor)]
    )
    assert rc == 0
    rows = list(csv.DictReader(floor.open()))
    assert [r["case_id"] for r in rows] == ["gone", "same", "slow"]
    assert {r["scope"] for r in rows} == {"across"}
    assert list(rows[0]) == ["scope", *CASE_KEY, "floor_rel", "n_pairs"]
    assert all(float(r["floor_rel"]) < 0.05 for r in rows)


def test_gate_suite_covers_every_domain_and_each_case_is_complete() -> None:
    gate = suite_cases("gate")
    covered = {(c.domain, c.operation) for c in gate}
    for need in [
        ("image", "read_full"),
        ("cutout", "cutout"),
        ("compressed", "read_full"),
        ("compressed", "write"),
        ("table", "read_full"),
        ("table", "projection"),
        ("table", "where"),
        ("table", "row_slice"),
        ("header", "read_header"),
        ("loader", "epoch"),
    ]:
        assert need in covered, need
    assert len({c.case_id for c in CASES}) == len(CASES)
    for c in CASES:
        # In-process cases run every library comparator; cli cases pair the
        # torchfits command line with the tool it replaces (fpack, ...).
        peers = {"astropy", "fitsio", "cfitsio"} if c.domain != "cli" else set()
        assert {"torchfits"} | peers <= set(c.impls), c.case_id
        assert len(c.impls) >= 2, c.case_id
        assert c.fixture == "" or c.fixture in FIXTURES, c.case_id


def test_scorecard_names_a_release_by_its_version() -> None:
    """A pin, a wheel built from a release's source, or git+URL@vX: r<X>."""
    sc = _load_scorecard()
    assert sc._release_name("torchfits==1.4.0") == "r1.4.0"
    whl = "/scratch/run/_wheels/release/torchfits-1.4.0-cp311-abi3-linux_x86_64.whl"
    assert sc._release_name(whl) == "r1.4.0"
    assert sc._release_name("git+https://github.com/astroai/torchfits@v1.4.0") == (
        "r1.4.0"
    )
    assert sc._release_name("torchfits<1.4") == "release"


def test_scorecard_scores_cases_comparators_releases_and_deficits(
    tmp_path: Path,
) -> None:
    """One page with per-case verdicts, per-comparator counts, releases."""
    sc = _load_scorecard()

    rng = np.random.default_rng(5)

    def arm(scale: float) -> np.ndarray:
        return scale * rng.lognormal(np.log(1e-3), 0.02, 240)

    run = _write_run(
        tmp_path,
        "sc",
        {
            ("candidate", "torchfits"): {
                "fast": arm(0.5),
                "even": arm(1.0),
                "slow": arm(3.0),
            },
            ("r1.3.3", "torchfits"): {
                "fast": arm(0.5),
                "even": arm(1.0),
                "slow": arm(1.0),
            },
            ("", "astropy"): {"fast": arm(2.0), "even": arm(1.0), "slow": arm(4.0)},
            ("", "cfitsio"): {"fast": arm(1.0), "even": arm(1.01), "slow": arm(1.0)},
        },
    )
    args = sc._parse_args(["--run", str(run), "--noise-floor", "none"])
    md = sc.render(run, args)
    assert "## Per comparator" in md and "## Per case" in md
    assert "**1 win, 1 tie, 1 loss**" in md
    # astropy: fast and slow are wins, even is a tie; cfitsio: one of each.
    assert "| astropy | 3 | 2 | 1 | 0 | 0 |" in md
    assert "| cfitsio | 3 | 1 | 1 | 1 | 0 |" in md
    # The release lost nothing on fast/even but 'slow' regressed 3x.
    assert "| r1.3.3 |" in md and "Regressions beyond the noise floor" in md
    assert "| slow | cfitsio |" in md  # the deficit list names the comparator
    assert "STILTS" in md  # unavailable comparators are listed
