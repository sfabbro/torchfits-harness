import numpy as np
from pathlib import Path

import pytest
import torch
from astropy.io import fits

import torchfits


def test_writing(tmp_path):
    filename = str(tmp_path / "test_write.fits")

    # Create TensorHDU
    data_tensor = torch.randn(10, 10)
    header_tensor = torchfits.Header({"TESTKEY": "TESTVAL"})
    hdu_tensor = torchfits.TensorHDU(data=data_tensor, header=header_tensor)

    # Create TableHDU
    data_table = {
        "col1": torch.tensor([1, 2, 3], dtype=torch.int32),
        "col2": torch.tensor([1.1, 2.2, 3.3], dtype=torch.float32),
    }
    header_table = torchfits.Header({"TBLKEY": "TBLVAL"})
    hdu_table = torchfits.TableHDU(data_table, header=header_table)

    # Create HDUList
    hdul = torchfits.HDUList([hdu_tensor, hdu_table])

    def assert_written(path: str) -> None:
        with fits.open(path) as hdul_astro:
            # Verify TensorHDU (Primary)
            # Handle endianness for PyTorch
            data_numpy = hdul_astro[0].data
            if data_numpy.dtype.byteorder == ">":
                data_numpy = data_numpy.astype(data_numpy.dtype.newbyteorder("<"))
            data_read = torch.tensor(data_numpy)
            assert torch.allclose(data_read, data_tensor)
            assert hdul_astro[0].header["TESTKEY"] == "TESTVAL"

            # Verify TableHDU (Extension 1)
            # Note: Astropy might read as BinTableHDU
            data_read_table = hdul_astro[1].data
            assert np.allclose(data_read_table["col1"], data_table["col1"].numpy())
            assert np.allclose(data_read_table["col2"], data_table["col2"].numpy())
            assert hdul_astro[1].header["TBLKEY"] == "TBLVAL"

    filenames = [filename, str(tmp_path / "test_write_hdulist.fits")]

    # Write via HDUList
    hdul.write(filenames[0], overwrite=True)
    assert_written(filenames[0])

    # Write via top-level helper
    torchfits.write(filenames[1], hdul, overwrite=True)
    assert_written(filenames[1])


def test_header_card_write_failure_is_not_silent(monkeypatch, tmp_path):
    """A failing native header-card write fails the public write.

    A tile-compressed write replays the ``header=`` cards through the native
    card writer after the pixels (``torchfits._C.write_hdu_header_cards``).
    When that fails the write raises and, being atomic, leaves the existing
    file as it was. (Pinned through the private
    ``_write_header_cards_if_supported`` helper before torchfits 1.4.0 moved
    it.)
    """
    path = tmp_path / "header_failure.fits"
    torchfits.write(str(path), torch.zeros((2, 2)), overwrite=True)
    before = path.read_bytes()

    def fail(*_args, **_kwargs):
        raise RuntimeError("header write failed")

    monkeypatch.setattr(torchfits._C, "write_hdu_header_cards", fail)
    with pytest.raises(RuntimeError, match="header write failed"):
        torchfits.write(
            str(path),
            torch.ones((2, 2)),
            header={"OBJECT": "M31"},
            compress="RICE_1",
            overwrite=True,
        )
    assert path.read_bytes() == before


def test_native_hdu_tensor_failure_is_not_replaced_by_empty_image(tmp_path):
    class BrokenHDU:
        def to_tensor(self):
            raise RuntimeError("cannot materialize image")

    import torchfits._cpp as cpp

    with pytest.raises(RuntimeError, match="cannot materialize image"):
        cpp.write_fits_file(str(tmp_path / "broken.fits"), [BrokenHDU()], True)


def test_failed_overwrite_preserves_existing_file(tmp_path):
    path = tmp_path / "preserved.fits"
    original = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    torchfits.write(str(path), original)
    before = path.read_bytes()

    # Invalid input is a ValueError since torchfits' "io: Let write() raise
    # the documented ValueError for invalid input".
    with pytest.raises(ValueError, match="Unsupported object/structure"):
        torchfits.write(
            str(path),
            {"bad": [{"nested": "object"}]},
            overwrite=True,
        )

    assert path.read_bytes() == before
    assert torch.equal(torchfits.read(str(path)), original)


def test_successful_overwrite_is_atomic_and_preserves_mode(tmp_path):
    path = tmp_path / "replaced.fits"
    torchfits.write(str(path), torch.zeros((2, 2)))
    path.chmod(0o640)
    assert torch.equal(torchfits.read(str(path)), torch.zeros((2, 2)))

    replacement = torch.ones((2, 2))
    torchfits.write(str(path), replacement, overwrite=True)

    assert torch.equal(torchfits.read(str(path)), replacement)
    assert path.stat().st_mode & 0o777 == 0o640


@pytest.mark.parametrize(
    "payload, error, message",
    [
        # Invalid values are ValueError; wrong types are TypeError, raised
        # unwrapped since torchfits 1.3.2 (d34c6f9, f1df71b) instead of the
        # RuntimeError wrapper of 1.3.1.
        ([], ValueError, "At least one writable HDU"),
        ([object()], TypeError, "Unsupported HDU item type"),
        ([{"data": "not a tensor"}], TypeError, "must be a torch.Tensor"),
        ([{"header": {"OBJECT": "M31"}}], ValueError, "must contain a 'data' tensor"),
    ],
)
def test_invalid_hdu_sequences_fail_instead_of_writing_empty_hdus(
    tmp_path, payload, error, message
):
    path = tmp_path / "invalid_sequence.fits"
    with pytest.raises(error, match=message) as excinfo:
        torchfits.write(str(path), payload)
    assert not isinstance(excinfo.value, RuntimeError)
    assert not path.exists()
    assert list(tmp_path.iterdir()) == [], "a temp file was left behind"


def test_table_write_bool_preserved(tmp_path):
    filename = str(tmp_path / "test_write_bool_table.fits")
    data_table = {"flag": torch.tensor([True, False, True], dtype=torch.bool)}
    torchfits.write(filename, data_table, overwrite=True)
    with fits.open(filename) as hdul:
        values = hdul[1].data["flag"]
        assert values.tolist() == [True, False, True]


def test_write_accepts_list_table_dict(tmp_path):
    filename = str(tmp_path / "test_write_list_table_dict.fits")
    table = {"flag": [True, False, True]}
    torchfits.write(filename, table, overwrite=True)
    with fits.open(filename) as hdul:
        values = hdul[1].data["flag"]
        assert values.tolist() == [True, False, True]


def test_table_write_rich_types_roundtrip(tmp_path):
    filename = str(tmp_path / "test_write_rich_table.fits")
    table = {
        "ID": np.array([1, 2, 3], dtype=np.int32),
        "NAME": ["alpha", "beta", "gamma"],
        "Z": np.array([1 + 2j, 3 + 4j, 5 + 6j], dtype=np.complex64),
        "VLA": [
            np.array([1, 2], dtype=np.int32),
            np.array([3], dtype=np.int32),
            np.array([4, 5, 6], dtype=np.int32),
        ],
    }
    torchfits.write(filename, table, header={"EXTNAME": "CATALOG"}, overwrite=True)
    with torchfits.open(filename) as hdul:
        table_hdu = hdul[1]
        assert table_hdu.header.get("EXTNAME") == "CATALOG"
        assert table_hdu.get_string_column("NAME") == ["alpha", "beta", "gamma"]
        vals = table_hdu["Z"]
        assert np.allclose(
            vals.numpy(), np.array([1 + 2j, 3 + 4j, 5 + 6j], dtype=np.complex64)
        )
        vla = table_hdu.get_vla_column("VLA")
        assert [v.tolist() for v in vla] == [[1, 2], [3], [4, 5, 6]]


def test_table_write_vla_object_column_roundtrip(tmp_path):
    path = str(tmp_path / "vla_object.fits")
    col = np.empty(3, dtype=object)
    col[0] = np.array([1, 2], dtype=np.int32)
    col[1] = np.array([3], dtype=np.int32)
    col[2] = np.array([4, 5, 6], dtype=np.int32)
    torchfits.write(path, {"VLA": col}, overwrite=True)
    with torchfits.open(path) as hdul:
        vla = hdul[1].get_vla_column("VLA")
        assert [v.tolist() for v in vla] == [[1, 2], [3], [4, 5, 6]]


def test_table_write_vla_readonly_items_roundtrip(tmp_path):
    path = str(tmp_path / "vla_readonly.fits")
    ro = np.arange(4, dtype=np.int32)
    ro.setflags(write=False)
    torchfits.write(path, {"VLA": [ro[:2], ro[2:]]}, overwrite=True)
    with torchfits.open(path) as hdul:
        vla = hdul[1].get_vla_column("VLA")
        assert [v.tolist() for v in vla] == [[0, 1], [2, 3]]


def test_table_write_all_none_column(tmp_path):
    """A column of nulls only has no type of its own. Since torchfits 1.4.1
    it is blank one-character text (``1A``) without a format, and the nulls
    of the format a ``schema=`` entry gives: empty cells under ``PE``."""
    path = str(tmp_path / "none.fits")
    torchfits.write(path, {"VLA": [None, None]}, overwrite=True)
    assert torchfits.read_header(path, 1)["TFORM1"].strip() == "1A"
    assert torchfits.table.read(path, hdu=1)["VLA"].to_pylist() == ["", ""]
    path = str(tmp_path / "vla_none.fits")
    torchfits.table.write(
        path, {"VLA": [None, None]}, schema={"VLA": {"format": "PE"}}, overwrite=True
    )
    with torchfits.open(path) as hdul:
        vla = hdul[1].get_vla_column("VLA")
        assert len(vla) == 2
        assert all(len(v) == 0 for v in vla)


def test_table_write_vla_all_empty_typed_roundtrip(tmp_path):
    path = str(tmp_path / "vla_all_empty.fits")
    torchfits.write(path, {"VLA": [np.array([], dtype=np.int16)] * 2}, overwrite=True)
    with torchfits.open(path) as hdul:
        vla = hdul[1].get_vla_column("VLA")
        assert all(v.tolist() == [] for v in vla)


def _vla_cells(path):
    with torchfits.open(path) as hdul:
        return [np.asarray(v).tolist() for v in hdul[1].get_vla_column("VLA")]


def test_table_write_vla_mixed_dtypes_take_their_promotion(tmp_path):
    """Variable-length cells of different dtypes take NumPy's promotion of
    them, integer cells kept exact (torchfits 1.4.1; 1.4.0 refused them)."""
    path = str(tmp_path / "vla_mixed.fits")
    table = {
        "VLA": [np.array([1, 2], dtype=np.int32), np.array([3, 4, 5], dtype=np.int64)]
    }
    torchfits.write(path, table, overwrite=True)
    assert torchfits.read_header(path, 1)["TFORM1"].startswith("1PK")
    assert _vla_cells(path) == [[1, 2], [3, 4, 5]]


def test_table_write_vla_bool_uint8_mix_takes_their_promotion(tmp_path):
    """Boolean and uint8 cells promote to uint8 (torchfits 1.4.1; 1.4.0
    refused them)."""
    path = str(tmp_path / "vla_bool_u8.fits")
    table = {"VLA": [np.array([True, False]), np.array([200, 7, 9], dtype=np.uint8)]}
    torchfits.write(path, table, overwrite=True)
    assert torchfits.read_header(path, 1)["TFORM1"].startswith("1PB")
    assert _vla_cells(path) == [[1, 0], [200, 7, 9]]


def test_table_write_vla_string_items_rejected(tmp_path):
    path = str(tmp_path / "vla_str.fits")
    table = {"VLA": [np.array([1, 2], dtype=np.int32), "oops"]}
    with pytest.raises(ValueError, match="Dictionary table writes"):
        torchfits.write(path, table, overwrite=True)


def test_table_write_vla_2d_items_rejected(tmp_path):
    path = str(tmp_path / "vla_2d.fits")
    table = {"VLA": [np.zeros((2, 3), dtype=np.int32), np.ones((4, 5), dtype=np.int32)]}
    with pytest.raises(ValueError, match="a variable-length cell is 1-D"):
        torchfits.write(path, table, overwrite=True)


def test_hdulist_write_vla_mixed_dtypes_take_their_promotion(tmp_path):
    """An HDUList writes variable-length cells of different dtypes as the
    other table writers do (torchfits 1.4.1; 1.4.0's C++ writer refused
    them: "single dtype")."""
    path = str(tmp_path / "vla_mixed_hdulist.fits")
    table_hdu = torchfits.TableHDU(
        {
            "VLA": [
                np.array([1, 2], dtype=np.int32),
                np.array([3, 4], dtype=np.int64),
            ]
        }
    )
    torchfits.write(path, torchfits.HDUList([table_hdu]), overwrite=True)
    assert torchfits.read_header(path, 1)["TFORM1"].startswith("1PK")
    assert _vla_cells(path) == [[1, 2], [3, 4]]


def test_table_write_object_string_bytes_decoded(tmp_path):
    path = str(tmp_path / "bytes_col.fits")
    col = np.empty(2, dtype=object)
    col[0] = b"hello"
    col[1] = None
    torchfits.write(path, {"S": col}, overwrite=True)
    with torchfits.open(path) as hdul:
        assert hdul[1].get_string_column("S") == ["hello", ""]


def test_table_write_complex_tensor_roundtrip(tmp_path):
    filename = str(tmp_path / "test_write_complex_tensor_table.fits")
    table = {
        "ID": torch.tensor([1, 2, 3], dtype=torch.int32),
        "Z": torch.tensor([1 + 2j, 3 + 4j, 5 + 6j], dtype=torch.complex64),
    }
    torchfits.write(filename, table, overwrite=True)
    with torchfits.open(filename) as hdul:
        vals = hdul[1]["Z"]
        assert np.allclose(
            vals.numpy(), np.array([1 + 2j, 3 + 4j, 5 + 6j], dtype=np.complex64)
        )


def test_write_compressed_image_roundtrip(tmp_path):
    filename = str(tmp_path / "test_write_compressed_image.fits")
    # Use an integer image to ensure lossless Rice compression.
    data = torch.arange(64 * 64, dtype=torch.int16).reshape(64, 64)
    torchfits.write(filename, data, overwrite=True, compress=True)
    out = torchfits.read(filename, hdu=1)
    assert torch.equal(out, data)


def test_write_compressed_hdulist_mixed(tmp_path):
    filename = str(tmp_path / "test_write_compressed_hdulist_mixed.fits")
    image = torch.arange(16 * 16, dtype=torch.int16).reshape(16, 16)
    table = {"ID": np.array([1, 2, 3], dtype=np.int32), "NAME": ["a", "b", "c"]}
    hdul = torchfits.HDUList(
        [
            torchfits.TensorHDU(
                data=image, header=torchfits.Header({"EXTNAME": "SCI"})
            ),
            torchfits.TableHDU(table, header=torchfits.Header({"EXTNAME": "CAT"})),
        ]
    )
    torchfits.write(filename, hdul, overwrite=True, compress=True)
    with torchfits.open(filename) as opened:
        assert len(opened) == 3
        assert opened[1].header.get("EXTNAME") == "SCI"
        assert opened[2].header.get("EXTNAME") == "CAT"
    assert torch.equal(torchfits.read(filename, hdu=1), image)
    table_out = torchfits.read(filename, hdu=2)
    assert table_out["ID"].tolist() == [1, 2, 3]


def test_write_compressed_hdulist_images_roundtrip(tmp_path):
    filename = str(tmp_path / "test_write_compressed_hdulist_images.fits")
    img0 = torch.arange(64, dtype=torch.int16).reshape(8, 8)
    img1 = torch.full((8, 8), 5, dtype=torch.int16)
    hdul = torchfits.HDUList(
        [
            torchfits.TensorHDU(
                data=img0, header=torchfits.Header({"EXTNAME": "SCI0"})
            ),
            torchfits.TensorHDU(
                data=img1, header=torchfits.Header({"EXTNAME": "SCI1"})
            ),
        ]
    )
    torchfits.write(filename, hdul, overwrite=True, compress=True)
    with torchfits.open(filename) as opened:
        assert len(opened) == 3
        assert opened[1].header.get("EXTNAME") == "SCI0"
        assert opened[2].header.get("EXTNAME") == "SCI1"
    assert torch.equal(torchfits.read(filename, hdu=1), img0)
    assert torch.equal(torchfits.read(filename, hdu=2), img1)


def test_write_compressed_image_tuple_roundtrip(tmp_path):
    filename = str(tmp_path / "test_write_compressed_image_tuple.fits")
    img0 = torch.arange(16, dtype=torch.int16).reshape(4, 4)
    img1 = torch.full((4, 4), 2, dtype=torch.int16)
    payload = (img0, img1)
    torchfits.write(filename, payload, overwrite=True, compress=True)
    assert torch.equal(torchfits.read(filename, hdu=1), img0)
    assert torch.equal(torchfits.read(filename, hdu=2), img1)


def test_compressed_write_rejects_dict_hdu_with_non_tensor_image_payload(tmp_path):
    filename = str(tmp_path / "test_write_compressed_dict_rejects_table_payload.fits")
    with pytest.raises(
        RuntimeError,
        match="Compressed FITS writing supports tensor image payloads",
    ):
        torchfits.write(
            filename,
            {"data": {"ID": torch.tensor([1, 2, 3], dtype=torch.int32)}},
            overwrite=True,
            compress=True,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_write_cuda_tensor_copies_to_host_before_fits_write(tmp_path):
    filename = str(tmp_path / "test_write_cuda_tensor_host_copy.fits")
    data = torch.arange(16, dtype=torch.float32, device="cuda").reshape(4, 4)
    torchfits.write(filename, data, overwrite=True)
    out = torchfits.read(filename, hdu=0)
    assert out.device.type == "cpu"
    assert torch.equal(out, data.cpu())


@pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    reason="MPS is not available",
)
def test_write_mps_tensor_copies_to_host_before_fits_write(tmp_path):
    filename = str(tmp_path / "test_write_mps_tensor_host_copy.fits")
    data = torch.arange(16, dtype=torch.float32, device="mps").reshape(4, 4)
    torchfits.write(filename, data, overwrite=True)
    out = torchfits.read(filename, hdu=0)
    assert out.device.type == "cpu"
    assert torch.equal(out, data.cpu())


def test_dict_image_hdu_form_uncompressed(tmp_path):
    """{'data': tensor, 'header': {...}} is a single image HDU on the plain
    write path (the same form the compressed path accepts)."""
    path = str(tmp_path / "dictimg.fits")
    data = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    torchfits.write(path, {"data": data, "header": {"OBJECT": "M31"}}, overwrite=True)
    assert torchfits.read_num_hdus(path) == 1
    assert torch.equal(torchfits.read(path), data)
    assert torchfits.read_header(path, hdu=0).get("OBJECT") == "M31"


def test_rewrite_ops_do_not_mutate_input_hdu(tmp_path):
    """insert_hdu/replace_hdu(header=) must not rewrite the caller's HDU."""
    from torchfits._io_engine._hdu_rewrite import insert_hdu, replace_hdu

    path = str(tmp_path / "mut.fits")
    torchfits.write(path, torch.zeros(2, 2), overwrite=True)
    item = torchfits.TensorHDU(
        torch.ones(2, 2), header=torchfits.Header({"MINE": "orig"})
    )
    insert_hdu(path, item, index=1, header={"NEW": 1})
    assert dict(item.header) == {"MINE": "orig"}

    path2 = str(tmp_path / "mut2.fits")
    torchfits.write(path2, torch.zeros(2, 2), overwrite=True)
    item2 = torchfits.TensorHDU(
        torch.ones(2, 2), header=torchfits.Header({"MINE": "orig"})
    )
    replace_hdu(path2, 0, item2, header={"NEW": 2})
    assert dict(item2.header) == {"MINE": "orig"}


def test_bytes_header_value_rejected_on_compressed_rewrite(tmp_path):
    """Non-ASCII bytes header values must raise, never decode into a silently
    shortened card on the no-replay rewrite path."""
    path = str(tmp_path / "rawb.fits")
    torchfits.write(path, torch.zeros(2, 2), overwrite=True, compress=True)
    before = Path(path).read_bytes()
    bad = torchfits.TensorHDU(
        torch.ones(2, 2), header=torchfits.Header({"RAW": b"\xff\xfe"})
    )
    # HDU 1 is the compressed image: compress= cannot target the primary.
    with pytest.raises(UnicodeDecodeError):
        torchfits.replace_hdu(path, 1, bad, compress=True)
    assert Path(path).read_bytes() == before


def test_write_sequence_with_quantize_rejected(tmp_path):
    """quantize= on multi-HDU sequences must raise QuantizeError, compressed or not."""
    from torchfits._io_engine._write_helpers import QuantizeError

    t1 = torch.ones(2, 2, dtype=torch.float32)
    t2 = torch.zeros(2, 2, dtype=torch.float32)

    p1 = str(tmp_path / "plain_seq.fits")
    with pytest.raises(QuantizeError, match="not multi-HDU sequences"):
        torchfits.write(p1, [t1, t2], quantize="lossless")

    p2 = str(tmp_path / "comp_seq.fits")
    with pytest.raises(QuantizeError, match="not multi-HDU sequences"):
        torchfits.write(p2, [t1, t2], compress=True, quantize="lossless")
