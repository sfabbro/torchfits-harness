"""Comparator registry and drivers.

Every comparator in the 1.4.0 decision has a driver in each case domain it
claims; the ones the plan names but this env cannot install are listed with a
reason; the CFITSIO-direct driver returns what astropy reads. Nothing here
times anything.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import comparators  # noqa: E402
from benchmarks.ab_cases import CASES, FIXTURES, SkipArm, fixture_path  # noqa: E402

pytestmark = pytest.mark.independent

DECISION = ("astropy", "fitsio", "cfitsio", "fpack", "funpack", "fitsverify")


def test_decision_comparators_are_registered_and_stilts_is_listed() -> None:
    for name in DECISION:
        assert name in comparators.COMPARATORS
    assert "STILTS" in comparators.UNAVAILABLE
    for name in ("nom.tam.fits", "CCfits", "EleFits", "FITSIO.jl"):
        assert name in comparators.UNAVAILABLE, name
    for why in comparators.UNAVAILABLE.values():
        assert len(why) > 20  # a reason, not a placeholder
    table = comparators.markdown()
    assert "STILTS" in table and "unavailable" in table


def test_every_comparator_has_a_driver_in_each_domain_it_claims() -> None:
    by_domain: dict[str, set[str]] = {}
    for case in CASES:
        by_domain.setdefault(case.domain, set()).update(case.impls)
    for comp in comparators.COMPARATORS.values():
        for domain in comp.domains:
            assert comp.name in by_domain.get(domain, set()), (comp.name, domain)
    # CFITSIO direct runs in every in-process case.
    for case in CASES:
        if case.domain != "cli":
            assert "cfitsio" in case.impls, case.case_id


def test_registered_comparators_are_present_in_the_pixi_env() -> None:
    # The harness env ships all of them (conda-forge cfitsio, fitsverify). A
    # plain venv (the CANFAR matrix leg) has no conda-forge binaries.
    import os

    if not os.environ.get("PIXI_ENVIRONMENT_NAME"):
        pytest.skip("not the harness pixi env (conda-forge comparator binaries)")
    for name in DECISION + ("imcopy",):
        assert comparators.missing(name) == "", (name, comparators.missing(name))
        assert comparators.version(name)


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("cmp_fx")
    for name in (
        "img_scaled_i16",
        "img_medium_u8",
        "mef_8x256",
        "comp_rice_i16",
        "comp_hcompress_i16",
        "table_1k",
        "header_300",
    ):
        FIXTURES[name](fixture_path(d, name))
    return d


def test_cfitsio_direct_reads_what_astropy_reads(fixtures: Path) -> None:
    from astropy.io import fits

    from benchmarks import cfitsio_ctypes as cf

    for name, hdu in (
        ("img_scaled_i16", 0),
        ("img_medium_u8", 0),
        ("mef_8x256", 5),
        ("comp_rice_i16", 1),
        ("comp_hcompress_i16", 1),
    ):
        p = fixture_path(fixtures, name)
        ours = cf.read_image(p, hdu)
        ref = fits.getdata(p, hdu)
        assert ours.dtype == ref.dtype.newbyteorder("="), name
        np.testing.assert_array_equal(ours, ref, err_msg=name)
    p = fixture_path(fixtures, "comp_rice_i16")
    np.testing.assert_array_equal(
        cf.read_section(p, 1, (100, 120, 200, 260)),
        fits.getdata(p, 1)[120:260, 100:200],
    )
    p = fixture_path(fixtures, "table_1k")
    ref = fits.getdata(p, 1)
    rows = cf.read_table(p)
    for col in ref.names:
        want = ref[col] if col != "BAND" else np.char.encode(ref[col])
        np.testing.assert_array_equal(rows[col], want, err_msg=col)
    np.testing.assert_array_equal(cf.read_table(p, 1, 11, 5)["ID"], ref["ID"][10:15])
    np.testing.assert_array_equal(cf.read_columns(p, 1, ["MAG"])["MAG"], ref["MAG"])
    np.testing.assert_array_equal(
        cf.read_where(p, 1, "MAG", "MAG > 25.0"), ref["MAG"][ref["MAG"] > 25.0]
    )
    header = cf.read_header(fixture_path(fixtures, "header_300"))
    assert len(header) % 80 == 0 and "KEY0299" in header


@pytest.mark.parametrize("compress", [None, "RICE_1", "GZIP_2"])
def test_cfitsio_direct_writes_files_astropy_reads(
    tmp_path: Path, compress: str | None
) -> None:
    from astropy.io import fits

    from benchmarks import cfitsio_ctypes as cf

    data = np.arange(96 * 64, dtype=np.int16).reshape(96, 64)
    out = tmp_path / "w.fits"
    cf.write_image(out, data, compress)
    with fits.open(out) as hdul:
        assert len(hdul) == (2 if compress else 1)
        np.testing.assert_array_equal(hdul[-1].data, data)


def test_missing_tool_is_a_skip_with_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    comparators.missing.cache_clear()
    monkeypatch.setenv("PATH", "/nonexistent")
    try:
        with pytest.raises(SkipArm, match="fpack not on PATH"):
            comparators.require("fpack")
    finally:
        comparators.missing.cache_clear()
