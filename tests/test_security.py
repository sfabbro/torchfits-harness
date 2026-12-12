import os
import shutil

import numpy as np
import pytest
import torch
from astropy.io import fits

import torchfits


def test_image_with_more_than_nine_axes_is_rejected_safely(tmp_path):
    path = tmp_path / "ten-dimensional.fits"
    fits.PrimaryHDU(np.zeros((1,) * 10, dtype=np.uint8)).writeto(path)

    with pytest.raises(RuntimeError, match="at most 9 axes"):
        torchfits.read_tensor(str(path))


def test_read_path_with_literal_bracket_in_directory(tmp_path):
    """Regression: a literal '[' in a directory component
    (not a trailing CFITSIO extended-filename section) must not be
    misdetected as extension syntax. CFITSIO's URL-aware `fits_open_file`
    genuinely fails to parse such paths ("parse error in input file URL"),
    so torchfits must route them through `fits_open_diskfile` instead.
    """
    data = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    src = tmp_path / "image.fits"
    torchfits.write(str(src), data, overwrite=True)

    bracket_dir = tmp_path / "[data]"
    bracket_dir.mkdir()
    path = str(bracket_dir / "image.fits")
    shutil.copy(src, path)

    for use_mmap in (True, False):
        out = torchfits.read(path, mmap=use_mmap)
        assert torch.equal(out, data), f"mismatch for mmap={use_mmap}"

    hdr = torchfits.read_header(path, 0)
    assert hdr["NAXIS"] == 2


def _exception_chain(exc):
    chain = []
    while exc is not None and all(exc is not seen for seen in chain):
        chain.append(exc)
        exc = exc.__cause__ or exc.__context__
    return chain


def _shell_canary(tmp_path, monkeypatch):
    """A canary directory plus PATH shims that drop a file there when run.

    The payloads call ``echo`` / ``ls`` / ``id`` / ``sh`` / ``touch``; with the
    shims first on PATH, any spawned shell that resolves one of them leaves a
    file behind. ``echo`` is also a shell builtin, so callers additionally
    check the captured fd output for its text.
    """
    canary = tmp_path / "canary"
    shims = tmp_path / "shims"
    canary.mkdir()
    shims.mkdir()
    for tool in ("echo", "ls", "id", "sh", "bash", "touch", "cat"):
        shim = shims / tool
        shim.write_text(f"#!/bin/sh\n: > '{canary}/{tool}'\n")
        shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{shims}{os.pathsep}{os.environ['PATH']}")
    return canary


_INJECTION_READERS = {
    "read": lambda p: torchfits.read(p),
    "read(mmap=False)": lambda p: torchfits.read(p, mmap=False),
    "read_tensor": lambda p: torchfits.read_tensor(p),
    "read_header": lambda p: torchfits.read_header(p, 0),
    "read_num_hdus": lambda p: torchfits.read_num_hdus(p),
    "open": lambda p: torchfits.open(p),
    "HDUList.fromfile": lambda p: torchfits.HDUList.fromfile(p),
    "table.read": lambda p: torchfits.table.read(p, hdu=1),
    "insert_hdu": lambda p: torchfits.insert_hdu(p, torch.zeros(2, 2), index=1),
}


@pytest.mark.parametrize(
    "filename",
    [
        "| echo 'pwned'",
        " | ls",
        "valid.fits |",
        "valid.fits | ",
        "|/bin/sh -c 'touch /tmp/pwned'",
        "!| echo 'pwned'",
        "!! | ls",
        "! !| id",
        "sh://echo 'pwned'",
        " !sh://ls",
        "! ! sh://id",
        "SH://touch /tmp/pwned",
        "! \tSh://id",
    ],
)
def test_security_cve_cfitsio_command_injection(filename, tmp_path, monkeypatch, capfd):
    """No public entry point executes CFITSIO pipe / ``sh://`` filenames.

    The native guard (``check_fits_filename_security``) still rejects every
    such name before CFITSIO sees it; the raw extension is exercised as well
    as the Python facade, since pipe and ``sh://`` rejection belongs to the
    native CFITSIO boundary. Since 1.3.2 (torchfits 0ae0f60 and 151225d;
    changelog 1.3.2rc1 "Behaviour changes": a missing local file raises
    ``FileNotFoundError``, also a ``RuntimeError``, on every route) a *missing*
    local path is reported as ``FileNotFoundError`` raised from that guard's
    "Security Error"; when a file of that literal name exists, the guard's
    error surfaces directly and the file is never opened.

    The payloads target a canary under tmp_path (not /tmp/pwned) and PATH shims
    for the commands they name; nothing may run, on any route, in either state.
    """
    import torchfits._C as native
    from torchfits.cli.main import main as cli_main

    canary = _shell_canary(tmp_path, monkeypatch)
    filename = filename.replace("/tmp/pwned", str(canary / "pwned"))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    # 1. The file does not exist.
    for label, call in _INJECTION_READERS.items():
        # read_header reports open failures as OSError (its documented type).
        with pytest.raises((RuntimeError, OSError)) as excinfo:
            call(filename)
        chain = _exception_chain(excinfo.value)
        if "unsupported URL scheme" in str(excinfo.value):
            # torchfits 1.4 refuses a scheme it does not read (``sh://``) at
            # the Python URL gate, before any native code sees the name: a
            # stronger refusal than the native guard's. Nothing was opened.
            assert all(
                "unsupported URL scheme" in str(exc) or "Security Error" in str(exc)
                for exc in chain
            ), f"{label}: {filename!r} reached an open: {chain!r}"
            continue
        if "Security Error" not in str(excinfo.value):
            # The only other allowed outcome is the missing-file report: either
            # raised from the native guard's rejection, or (open/HDUList and
            # the HDU editors) from a Python existence check made before any
            # native open.
            assert isinstance(excinfo.value, FileNotFoundError), (label, chain)
            assert "FITS file not found" in str(excinfo.value), (label, chain)
            assert all(
                "Security Error" in str(exc) or "FITS file not found" in str(exc)
                for exc in chain
            ), f"{label}: {filename!r} reached an open: {chain!r}"
    with pytest.raises(RuntimeError, match="Security Error"):
        native.open_fits_file(filename, "r")
    assert os.listdir(work) == [], "a rejected read created a file"

    # 2. A valid FITS file exists under the literal hostile name: the guard
    # must still refuse it rather than open (or execute) anything. Leading
    # spaces are CFITSIO's open prefix, not part of the name: since torchfits
    # 1.4.1 every route checks and opens the file after them, as CFITSIO
    # does, so that file is planted too (a missing one would end the routes
    # at "FITS file not found" before the guard).
    literal = work / filename
    fits.PrimaryHDU(np.zeros((2, 2), dtype=np.float32)).writeto(work / "ok.fits")
    planted = [literal]
    if filename.lstrip(" ") != filename:
        planted.append(work / filename.lstrip(" "))
    for target in planted:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((work / "ok.fits").read_bytes())
    original = literal.read_bytes()
    for label, call in _INJECTION_READERS.items():
        # The native guard, or the Python URL gate for a scheme torchfits
        # does not read (sh://): both refuse before anything is opened.
        with pytest.raises(
            (RuntimeError, OSError), match="Security Error|unsupported URL scheme"
        ):
            call(filename)
    with pytest.raises(RuntimeError, match="Security Error"):
        native.open_fits_file(filename, "r")
    for argv in (["info", filename], ["header", filename], ["stats", filename]):
        assert cli_main(argv) != 0, argv
    assert all(target.read_bytes() == original for target in planted)

    # 3. Nothing executed: no shim ran, no builtin echo/id output, and the
    # canary target of the touch payloads does not exist.
    assert sorted(os.listdir(canary)) == []
    out, err = capfd.readouterr()
    lines = {line.strip() for line in (out + err).splitlines()}
    assert "pwned" not in lines
    assert not any(line.startswith("uid=") for line in lines)


# Every native entry point in torchfits._cpp._PATH_FIRST -- i.e. every symbol
# whose FIRST positional argument is a FITS path -- called directly on
# torchfits._C so the C++ check_fits_filename_security guard is what is under
# test (torchfits._cpp additionally wraps these in the Python SSRF guard,
# which is a different layer with a different error).
#
# The CVE test above pins exactly two of them (the Python façade and
# native.open_fits_file). This table pins the whole surface, so dropping the
# guard from any one C++ entry point -- or adding a new path-taking one and
# forgetting it -- fails here instead of silently reopening the hole.
#
# The trailing-argument tuples are the minimum each binding needs to reach its
# open call. They are deliberately NON-trivial: insert_rows, update_rows and
# delete_rows all `return` early on an empty payload / zero row count *before*
# the security check, so a no-op call never reaches the guard. That ordering is
# benign (the early return happens before any file is opened, so nothing can be
# executed), but it means a no-op argument tuple would make this gate pass
# vacuously. insert/update/delete therefore get a one-row payload.
_PATH_FIRST_GUARD_ARGS = {
    "append_fits_table_rows": (1, {"A": torch.zeros(1, dtype=torch.float32)}),
    "delete_fits_table_rows": (1, 1, 1),
    "delete_hdu_header_key": (1, "KEY"),
    "drop_fits_table_columns": (1, []),
    "insert_fits_table_rows": (1, {"A": torch.zeros(1, dtype=torch.float32)}, 1),
    "open_and_read_headers": (0,),
    "open_fits_file": ("r",),
    "read_colnames": (0,),
    "read_fits_table": (),
    "read_fits_table_filtered": (1, [], []),
    "read_fits_table_rows": (),
    "read_fits_table_rows_numpy": (),
    "read_full": (0,),
    "read_full_cached": (0, False),
    "read_full_nocache": (0, False),
    "read_full_raw": (0,),
    "read_full_raw_with_scale": (0,),
    "read_full_unmapped_raw": (0,),
    "read_hdus_batch": ([1],),
    "read_header_dict": (0,),
    "read_hdu_type": (0,),
    "read_keys": (0, []),
    "read_nrows": (0,),
    "read_num_hdus": (),
    "read_shape": (0,),
    "read_table_info": (0,),
    "rename_fits_table_columns": (1, {}),
    "resolve_hdu_name_cached": ("SCI",),
    "update_fits_table_rows": (1, {"A": torch.zeros(1, dtype=torch.float32)}, 1, 1),
    "update_fits_table_rows_mmap": (
        1,
        {"A": torch.zeros(1, dtype=torch.float32)},
        1,
        1,
    ),
    "verify_hdu_checksums": (),
    "write_fits_file": ([], False),
    "write_fits_file_compressed_images": ([], False),
    "write_fits_table": ({}, {}, False),
    "write_hdu_checksums": (),
    "write_hdu_header_cards": (0, []),
}


def test_path_first_native_entry_points_are_all_classified():
    """No path-taking native entry point may escape the guard table below.

    Keeps the table honest when _cpp.__all__/_PATH_FIRST grows: an unclassified
    name fails here rather than being silently untested.
    """
    from torchfits._cpp import _PATH_FIRST

    assert set(_PATH_FIRST_GUARD_ARGS) == set(_PATH_FIRST), (
        "torchfits._cpp._PATH_FIRST and _PATH_FIRST_GUARD_ARGS disagree; "
        f"unclassified={sorted(set(_PATH_FIRST) - set(_PATH_FIRST_GUARD_ARGS))} "
        f"stale={sorted(set(_PATH_FIRST_GUARD_ARGS) - set(_PATH_FIRST))}"
    )


@pytest.mark.parametrize("name", sorted(_PATH_FIRST_GUARD_ARGS))
@pytest.mark.parametrize(
    "filename", ["| echo pwned", "sh://echo pwned", "valid.fits |", "!| echo pwned"]
)
def test_native_path_entry_points_reject_command_injection(
    name, filename, tmp_path, monkeypatch
):
    """Every path-first native entry point rejects CFITSIO command-injection syntax.

    Runs with the CWD inside tmp_path: if a guard were ever removed from a
    write-capable entry point, the call would try to create the hostile
    filename and this test must not leave that behind in the repo.
    """
    import torchfits._C as native

    monkeypatch.chdir(tmp_path)
    entry = getattr(native, name, None)
    assert entry is not None, f"{name} is no longer exported by torchfits._C"

    with pytest.raises(RuntimeError, match="Security Error"):
        entry(filename, *_PATH_FIRST_GUARD_ARGS[name])

    assert os.listdir(tmp_path) == [], f"{name} created a file for a rejected filename"


def test_forced_overwrite_prefix_allowed():
    """Leading '!' is valid CFITSIO overwrite syntax and must not bypass pipe checks."""
    # A bare `except Exception: pass` used to guard this, which made the test
    # unfailable: the guard raises HttpBlockedError (an OSError, not a
    # RuntimeError), so a block landed in the swallowing branch and passed.
    # Assert the *failure shape* instead -- CFITSIO's open error, not a block.
    # Since 1.3.2 (torchfits 0ae0f60, 151225d) the missing file is reported as
    # FileNotFoundError (also a RuntimeError) raised from that open error.
    with pytest.raises(FileNotFoundError) as excinfo:
        torchfits.read("!nonexistent_file.fits")
    assert isinstance(excinfo.value, RuntimeError)
    assert "FITS file not found: !nonexistent_file.fits" in str(excinfo.value)
    chain = [str(exc) for exc in _exception_chain(excinfo.value)]
    assert not any("security" in m.lower() for m in chain), f"path was blocked: {chain}"
    assert any("Could not open FITS file" in m for m in chain), chain


@pytest.mark.performance
def test_header_large_dict_construction_fast():
    """Regression: Header(dict) must stay O(N), not O(N^2) (PR #172)."""
    import time

    from torchfits.hdu import Header

    d = {f"KEY{i}": i for i in range(2000)}
    t0 = time.perf_counter()
    h = Header(d)
    elapsed = time.perf_counter() - t0
    assert len(h) == 2000
    assert elapsed < 0.5, f"Header(2000) took {elapsed:.3f}s; expected sub-second"


def test_valid_filenames_allowed():
    """Test that normal filenames are still allowed.

    Regression (deep-review unit 10): this was
    ``try: ... except RuntimeError: assert ... except FileNotFoundError: pass
    except Exception: pass``. HttpBlockedError subclasses OSError, so a guard
    that blocked *every* path fell into the final branch and the test still
    passed -- verified by forcing every guard to raise. It now asserts the
    failure shape: CFITSIO's open error, with no security text anywhere.
    Since 1.3.2 (torchfits 0ae0f60, 151225d) that open error is the cause of
    the FileNotFoundError (also a RuntimeError) reported for a missing file.
    """
    with pytest.raises(FileNotFoundError) as excinfo:
        torchfits.read("nonexistent_file.fits")
    assert isinstance(excinfo.value, RuntimeError)
    assert "FITS file not found: nonexistent_file.fits" in str(excinfo.value)
    chain = [str(exc) for exc in _exception_chain(excinfo.value)]
    assert not any("security" in m.lower() for m in chain), f"path was blocked: {chain}"
    assert any("Could not open FITS file" in m for m in chain), chain


def test_read_blocks_private_cfitsio_http_url():
    """Core read must SSRF-block private http URLs before CFITSIO opens them."""
    from torchfits.http_util import HttpBlockedError

    with pytest.raises(HttpBlockedError, match="private"):
        torchfits.read("http://127.0.0.1:9/x.fits")
    with pytest.raises(HttpBlockedError, match="private"):
        torchfits.read("https://10.0.0.1/x.fits[1]")
    with pytest.raises(HttpBlockedError, match="private"):
        torchfits.read("!ftp://192.168.1.1/x.fits")
    with pytest.raises(HttpBlockedError, match="private"):
        torchfits.read_header("http://127.0.0.1:9/x.fits")
    with pytest.raises(HttpBlockedError, match="private"):
        torchfits.read_batch(["http://127.0.0.1:9/x.fits"])
    with pytest.raises(HttpBlockedError, match="private"):
        torchfits.read_subset("ftp://192.168.1.1/x.fits", 0, 0, 0, 1, 1)
    with pytest.raises(HttpBlockedError, match="private"):
        torchfits.open_subset_reader("!http://127.0.0.1:9/x.fits")
    with pytest.raises(HttpBlockedError, match="private"):
        torchfits.HDUList.fromfile("http://127.0.0.1:9/x.fits")
    with pytest.raises(HttpBlockedError, match="private"):
        torchfits.TableHDU.from_fits("http://127.0.0.1:9/x.fits")
    with pytest.raises(HttpBlockedError, match="private"):
        torchfits.table.scan("http://127.0.0.1:9/x.fits")
    with pytest.raises(HttpBlockedError, match="private"):
        torchfits.table.scan_torch("http://127.0.0.1:9/x.fits")
    with pytest.raises(HttpBlockedError, match="private"):
        torchfits.HDUList([torchfits.TensorHDU(data=torch.zeros(2, 2))]).write(
            "http://127.0.0.1:9/x.fits", overwrite=True
        )
    with pytest.raises(HttpBlockedError, match="private"):
        torchfits.read_batch_info(["http://127.0.0.1:9/x.fits"])
    with pytest.raises(HttpBlockedError, match="private"):
        torchfits.table.scan_polars("http://127.0.0.1:9/x.fits")
    with pytest.raises(HttpBlockedError, match="private"):
        torchfits._cpp.open_fits_file("http://127.0.0.1:9/x.fits", "r")
    with pytest.raises(HttpBlockedError, match="private"):
        torchfits._cpp.TableReader("http://127.0.0.1:9/x.fits", 1)


def test_guard_allows_public_network_url_for_cfitsio(monkeypatch):
    """Public network URLs pass the guard unchanged (CFITSIO still opens them)."""
    from torchfits import http_util
    from torchfits._io_engine.paths import guard_fits_path

    monkeypatch.setattr(http_util, "is_internal_url", lambda _url: False)
    assert (
        guard_fits_path("http://example.com/public.fits[1:10,1:10]")
        == "http://example.com/public.fits[1:10,1:10]"
    )
