# torchfits performance scorecard

Run `scorecard_linux_x86_64_bench_rc1h-bench-b_20261213_071027` (standard suite, profile full), 2026-12-13T07:18:33+0000, Linux x86_64, 278.7 s. Candidate: torchfits 1.4.1rc1 (this env), torch 2.14.1.
Comparators: astropy 8.0.3; cfitsio 4.06 (libcfitsio.so.4.6.4); fitsio 1.4.2; fitsverify CFITSIO 4.06 (libcfitsio.so.4.6.4); fpack 1.7.0 (Dec 2013) CFITSIO version 4.060; funpack 1.7.0 (Dec 2013) CFITSIO version 4.060; imcopy CFITSIO 4.06 (libcfitsio.so.4.6.4).
Release `r1.4.0`: torchfits 1.4.0 (/scratch/torchfits-harness/bench_rc1h-bench-b_20261213_071027/_wheels/release/torchfits-1.4.0-cp312-abi3-linux_x86_64.whl).

Verdicts: ratio = torchfits time / comparator time (below 1: torchfits faster), 95 % CI paired by round; **loss** when the ratio exceeds 1 + floor and the CI lies above 1, **win** when it is below 1 / (1 + floor) and the CI lies below 1, **tie** otherwise. Noise floor: `/scratch/torchfits-harness/bench_rc1h-bench-b_20261213_071027/gate-noise-floor-linux-x86_64.csv` (same-session floors) × 1.5, never below 5%; cases the floor file has not measured use their domain's 90th percentile.

## Summary

30 cases scored against the fastest comparator: **23 win, 3 tie, 4 loss**; geomean ratio 0.579.

## Per comparator

| comparator | cases | win | tie | loss | not run | geomean ratio |
|---|---|---|---|---|---|---|
| astropy | 26 | 26 | 0 | 0 | 0 | 0.096 |
| cfitsio | 25 | 23 | 2 | 0 | 0 | 0.371 |
| fitsio | 25 | 22 | 3 | 0 | 0 | 0.230 |
| fitsverify | 1 | 0 | 0 | 1 | 0 | 11.972 |
| fpack | 1 | 0 | 0 | 1 | 0 | 5.631 |
| funpack | 1 | 0 | 0 | 1 | 0 | 5.116 |
| imcopy | 1 | 0 | 0 | 1 | 0 | 12.044 |

## Per case (torchfits vs the fastest comparator)

| case | what | torchfits | fastest comparator | its time | ratio | 95% CI | floor | verdict |
|---|---|---|---|---|---|---|---|---|
| cli_header_300 | print a 300-card header (astropy fitsheader) | 173 ms | astropy | 447 ms | 0.387 | 0.36–0.42 | 6% | win |
| compressed_gzip2_int32 | GZIP_2 512x512 int32 | 1.82 ms | fitsio | 7.88 ms | 0.231 | 0.21–0.27 | 10% | win |
| compressed_hcompress_int16 | HCOMPRESS_1 512x512 int16 | 3.06 ms | fitsio | 13.5 ms | 0.226 | 0.20–0.27 | 20% | win |
| compressed_rice_int16 | RICE_1 1024x1024 int16 | 2.19 ms | fitsio | 15.1 ms | 0.145 | 0.13–0.17 | 5% | win |
| compressed_write_gzip2_int16 | write GZIP_2 512x512 int16 | 13.4 ms | fitsio | 44.3 ms | 0.303 | 0.25–0.39 | 23% | win |
| compressed_write_rice_int16 | write RICE_1 1024x1024 int16 | 16.5 ms | cfitsio | 22.5 ms | 0.733 | 0.65–0.80 | 5% | win |
| cutout_large_64 | 64x64 cutout of 2048x2048 float32 | 92.8 µs | cfitsio | 162 µs | 0.573 | 0.43–0.67 | 5% | win |
| cutout_rice_100 | 100x100 cutout of RICE 1024x1024 int16 | 440 µs | cfitsio | 1.55 ms | 0.284 | 0.27–0.34 | 8% | win |
| header_300_cards | primary header, 300 cards | 17.3 µs | cfitsio | 102 µs | 0.170 | 0.15–0.19 | 31% | win |
| image_cube_float32 | 16x256x256 float32 cube | 935 µs | cfitsio | 1.79 ms | 0.523 | 0.46–0.61 | 6% | win |
| image_large_float32 | 2048x2048 float32 (16 MB) | 6.54 ms | cfitsio | 9.15 ms | 0.715 | 0.65–0.82 | 5% | win |
| image_medium_float32 | 1024x1024 float32 | 735 µs | cfitsio | 1.05 ms | 0.699 | 0.55–0.90 | 5% | win |
| image_medium_uint8 | 1024x1024 uint8 | 179 µs | cfitsio | 197 µs | 0.906 | 0.82–0.97 | 5% | win |
| image_mef_ext5 | MEF, read extension 5 of 8 | 62.6 µs | cfitsio | 130 µs | 0.479 | 0.37–0.55 | 13% | win |
| image_scaled_int16 | 1024x1024 int16, BSCALE/BZERO | 565 µs | cfitsio | 1.57 ms | 0.361 | 0.27–0.46 | 16% | win |
| image_small_int16 | 64x64 int16 | 23.3 µs | fitsio | 32.8 µs | 0.708 | 0.58–0.79 | 43% | tie |
| image_write_float32 | write 1024x1024 float32 | 6.84 ms | cfitsio | 6.82 ms | 1.003 | 0.87–1.10 | 5% | tie |
| loader_epoch_64 | DataLoader epoch, 64 x 64x64 float32 files | 4.37 ms | fitsio | 4.77 ms | 0.918 | 0.77–1.04 | 12% | tie |
| loader_workers_rice | DataLoader epoch, 4 persistent workers, 16 RICE 1024x1024 int16 files | 68.6 ms | cfitsio | 121 ms | 0.568 | 0.52–0.60 | 5% | win |
| table_large_projection | 200k rows, 2 of 8 cols | 646 µs | astropy | 7.25 ms | 0.089 | 0.08–0.10 | 6% | win |
| table_large_read | 200k rows x 8 cols | 1.54 ms | cfitsio | 5.98 ms | 0.257 | 0.22–0.35 | 59% | win |
| table_large_rows | 1k-row window of 200k | 80 µs | cfitsio | 173 µs | 0.462 | 0.38–0.55 | 17% | win |
| table_large_where | where MAG > 25 (~8% keep) on 200k rows | 1.46 ms | astropy | 7.44 ms | 0.197 | 0.17–0.22 | 5% | win |
| table_narrow_read | 100k rows x 4 narrow cols | 268 µs | cfitsio | 650 µs | 0.412 | 0.33–0.48 | 13% | win |
| table_small_projection | 1k rows, 2 of 8 cols | 49.3 µs | cfitsio | 263 µs | 0.187 | 0.15–0.25 | 5% | win |
| table_small_read | 1k rows x 8 cols | 67.4 µs | cfitsio | 165 µs | 0.408 | 0.31–0.46 | 8% | win |
| cli_verify_mef | standard conformance of a 9-HDU MEF (fitsverify) | 180 ms | fitsverify | 15 ms | 11.972 | 11.57–12.10 | 5% | **loss** |
| cli_compress_rice | compress 1024x1024 int16 to RICE_1 (fpack) | 304 ms | fpack | 54 ms | 5.631 | 5.21–5.92 | 5% | **loss** |
| cli_decompress_rice | expand RICE_1 1024x1024 int16 (funpack) | 260 ms | funpack | 50.8 ms | 5.116 | 4.94–5.25 | 7% | **loss** |
| cli_cutout_large | 256x256 cutout of 2048x2048 float32 to a file (imcopy) | 252 ms | imcopy | 20.9 ms | 12.044 | 11.69–13.85 | 5% | **loss** |

## Earlier releases

Candidate against each release (win = the candidate is faster).

| release | version | cases | win | tie | regression | geomean ratio |
|---|---|---|---|---|---|---|
| r1.4.0 | 1.4.0 | 30 | 2 | 28 | 0 | 0.996 |

No regression beyond the noise floor.

## Deficits

Every case torchfits loses beyond the noise floor, against any comparator; causes and accepted reasons come from `benchmarks/baselines/deficit_causes.json`.

| case | vs | ratio | measured cause | accepted reason |
|---|---|---|---|---|
| cli_cutout_large | imcopy | 12.04 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; imcopy reads the 256x256 section in ~7 ms | yes for 1.4.0: same as cli_compress_rice (in process, torchfits.read_subset beats CFITSIO direct: cutout_large_64) |
| cli_verify_mef | fitsverify | 11.97 | no torch import here: interpreter start (~20 ms) + CLI module imports (~65 ms, python -X importtime) + the --strict structural walk in Python (~35 ms) against fitsverify's C binary (~5 ms) | Python CLI floor; per-file cost amortises with `torchfits verify -J` over many files |
| cli_compress_rice | fpack | 5.63 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; the RICE encode itself is ~10 ms. fpack is a C binary (~16 ms total) | yes for 1.4.0: a Python process cannot start in a C binary's 15 ms; per-file cost amortises with `torchfits compress -J` over many files or `torchfits.write(compress=...)` in process |
| cli_decompress_rice | funpack | 5.12 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; funpack is a C binary (~17 ms) | yes for 1.4.0: same as cli_compress_rice |

## Comparators with no driver here

| comparator | why |
|---|---|
| STILTS | not on conda-forge (checked `pixi search stilts`); the decision limits comparators to conda-forge/PyPI packages. The jar and openjdk are fetchable, so a later release can add it as an opt-in lane |
| nom.tam.fits | Java, Maven-only; not on conda-forge or PyPI (outside the decision) |
| CCfits | conda-forge has ccfits 2.6, but a C++ driver needs a compiler toolchain in this env and CCfits is not in the 1.4.0 decision; CFITSIO direct covers the C ceiling it would measure |
| EleFits | not on conda-forge or PyPI |
| fitsio (Rust crate) / fitsrs | crates.io only (needs cargo); not on conda-forge or PyPI |
| FITSIO.jl | Julia package; outside the conda-forge/PyPI decision |

