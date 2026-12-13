# torchfits performance scorecard

Run `scorecard_linux_x86_64_bench_rc1c-bench-a_20261213_043002` (standard suite, profile full), 2026-12-13T04:37:47+0000, Linux x86_64, 275.8 s. Candidate: torchfits 1.4.1rc1 (this env), torch 2.14.1.
Comparators: astropy 8.0.3; cfitsio 4.06 (libcfitsio.so.4.6.4); fitsio 1.4.2; fitsverify CFITSIO 4.06 (libcfitsio.so.4.6.4); fpack 1.7.0 (Dec 2013) CFITSIO version 4.060; funpack 1.7.0 (Dec 2013) CFITSIO version 4.060; imcopy CFITSIO 4.06 (libcfitsio.so.4.6.4).
Release `r1.4.0`: torchfits 1.4.0 (/scratch/torchfits-harness/bench_rc1c-bench-a_20261213_043002/_wheels/release/torchfits-1.4.0-cp312-abi3-linux_x86_64.whl).

Verdicts: ratio = torchfits time / comparator time (below 1: torchfits faster), 95 % CI paired by round; **loss** when the ratio exceeds 1 + floor and the CI lies above 1, **win** when it is below 1 / (1 + floor) and the CI lies below 1, **tie** otherwise. Noise floor: `/scratch/torchfits-harness/bench_rc1c-bench-a_20261213_043002/gate-noise-floor-linux-x86_64.csv` (same-session floors) × 1.5, never below 5%; cases the floor file has not measured use their domain's 90th percentile.

## Summary

30 cases scored against the fastest comparator: **20 win, 6 tie, 4 loss**; geomean ratio 0.638.

## Per comparator

| comparator | cases | win | tie | loss | not run | geomean ratio |
|---|---|---|---|---|---|---|
| astropy | 26 | 26 | 0 | 0 | 0 | 0.109 |
| cfitsio | 25 | 19 | 6 | 0 | 0 | 0.418 |
| fitsio | 25 | 23 | 2 | 0 | 0 | 0.259 |
| fitsverify | 1 | 0 | 0 | 1 | 0 | 11.590 |
| fpack | 1 | 0 | 0 | 1 | 0 | 5.400 |
| funpack | 1 | 0 | 0 | 1 | 0 | 4.892 |
| imcopy | 1 | 0 | 0 | 1 | 0 | 11.643 |

## Per case (torchfits vs the fastest comparator)

| case | what | torchfits | fastest comparator | its time | ratio | 95% CI | floor | verdict |
|---|---|---|---|---|---|---|---|---|
| cli_header_300 | print a 300-card header (astropy fitsheader) | 164 ms | astropy | 425 ms | 0.386 | 0.37–0.39 | 5% | win |
| compressed_gzip2_int32 | GZIP_2 512x512 int32 | 1.97 ms | cfitsio | 5.49 ms | 0.360 | 0.34–0.38 | 5% | win |
| compressed_hcompress_int16 | HCOMPRESS_1 512x512 int16 | 3.92 ms | fitsio | 11 ms | 0.357 | 0.31–0.38 | 9% | win |
| compressed_rice_int16 | RICE_1 1024x1024 int16 | 2.16 ms | fitsio | 11.9 ms | 0.181 | 0.18–0.19 | 37% | win |
| compressed_write_gzip2_int16 | write GZIP_2 512x512 int16 | 16.6 ms | cfitsio | 47.8 ms | 0.347 | 0.33–0.36 | 19% | win |
| compressed_write_rice_int16 | write RICE_1 1024x1024 int16 | 18 ms | cfitsio | 17.9 ms | 1.002 | 0.73–1.09 | 8% | tie |
| cutout_large_64 | 64x64 cutout of 2048x2048 float32 | 98.9 µs | cfitsio | 132 µs | 0.748 | 0.52–0.79 | 49% | tie |
| cutout_rice_100 | 100x100 cutout of RICE 1024x1024 int16 | 475 µs | cfitsio | 1.41 ms | 0.338 | 0.27–0.42 | 9% | win |
| header_300_cards | primary header, 300 cards | 13.9 µs | cfitsio | 108 µs | 0.128 | 0.11–0.16 | 24% | win |
| image_cube_float32 | 16x256x256 float32 cube | 1.03 ms | cfitsio | 1.58 ms | 0.654 | 0.62–0.69 | 5% | win |
| image_large_float32 | 2048x2048 float32 (16 MB) | 7.38 ms | cfitsio | 8.37 ms | 0.883 | 0.83–0.90 | 16% | tie |
| image_medium_float32 | 1024x1024 float32 | 911 µs | cfitsio | 1.74 ms | 0.522 | 0.47–0.61 | 7% | win |
| image_medium_uint8 | 1024x1024 uint8 | 178 µs | cfitsio | 184 µs | 0.967 | 0.91–1.21 | 5% | tie |
| image_mef_ext5 | MEF, read extension 5 of 8 | 71.3 µs | cfitsio | 142 µs | 0.502 | 0.38–0.53 | 5% | win |
| image_scaled_int16 | 1024x1024 int16, BSCALE/BZERO | 476 µs | cfitsio | 1.56 ms | 0.306 | 0.27–0.39 | 39% | win |
| image_small_int16 | 64x64 int16 | 35.4 µs | fitsio | 43.8 µs | 0.807 | 0.63–1.38 | 5% | tie |
| image_write_float32 | write 1024x1024 float32 | 6.39 ms | cfitsio | 5.99 ms | 1.067 | 0.93–1.16 | 5% | tie |
| loader_epoch_64 | DataLoader epoch, 64 x 64x64 float32 files | 2.89 ms | fitsio | 4.26 ms | 0.679 | 0.60–0.83 | 5% | win |
| loader_workers_rice | DataLoader epoch, 4 persistent workers, 16 RICE 1024x1024 int16 files | 66.9 ms | fitsio | 125 ms | 0.533 | 0.50–0.57 | 6% | win |
| table_large_projection | 200k rows, 2 of 8 cols | 873 µs | astropy | 6.87 ms | 0.127 | 0.10–0.14 | 7% | win |
| table_large_read | 200k rows x 8 cols | 2.2 ms | cfitsio | 6.71 ms | 0.329 | 0.26–0.39 | 24% | win |
| table_large_rows | 1k-row window of 200k | 87.2 µs | cfitsio | 174 µs | 0.502 | 0.48–0.52 | 7% | win |
| table_large_where | where MAG > 25 (~8% keep) on 200k rows | 1.77 ms | astropy | 7.18 ms | 0.246 | 0.22–0.26 | 26% | win |
| table_narrow_read | 100k rows x 4 narrow cols | 290 µs | cfitsio | 662 µs | 0.438 | 0.41–0.47 | 9% | win |
| table_small_projection | 1k rows, 2 of 8 cols | 56.9 µs | cfitsio | 242 µs | 0.235 | 0.18–0.32 | 5% | win |
| table_small_read | 1k rows x 8 cols | 89.5 µs | cfitsio | 170 µs | 0.525 | 0.50–0.62 | 30% | win |
| cli_verify_mef | standard conformance of a 9-HDU MEF (fitsverify) | 176 ms | fitsverify | 15.2 ms | 11.590 | 11.39–11.87 | 5% | **loss** |
| cli_compress_rice | compress 1024x1024 int16 to RICE_1 (fpack) | 287 ms | fpack | 53.2 ms | 5.400 | 5.08–5.63 | 5% | **loss** |
| cli_decompress_rice | expand RICE_1 1024x1024 int16 (funpack) | 256 ms | funpack | 52.3 ms | 4.892 | 4.78–5.05 | 5% | **loss** |
| cli_cutout_large | 256x256 cutout of 2048x2048 float32 to a file (imcopy) | 245 ms | imcopy | 21.1 ms | 11.643 | 11.45–12.21 | 5% | **loss** |

## Earlier releases

Candidate against each release (win = the candidate is faster).

| release | version | cases | win | tie | regression | geomean ratio |
|---|---|---|---|---|---|---|
| r1.4.0 | 1.4.0 | 30 | 3 | 24 | 3 | 1.014 |

Regressions beyond the noise floor:

| release | case | release time | candidate | ratio | verdict |
|---|---|---|---|---|---|
| r1.4.0 | compressed_gzip2_int32 | 1.79 ms | 1.97 ms | 1.103 | loss |
| r1.4.0 | image_cube_float32 | 744 µs | 1.03 ms | 1.385 | loss |
| r1.4.0 | image_medium_uint8 | 134 µs | 178 µs | 1.332 | loss |

## Deficits

Every case torchfits loses beyond the noise floor, against any comparator; causes and accepted reasons come from `benchmarks/baselines/deficit_causes.json`.

| case | vs | ratio | measured cause | accepted reason |
|---|---|---|---|---|
| cli_cutout_large | imcopy | 11.64 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; imcopy reads the 256x256 section in ~7 ms | yes for 1.4.0: same as cli_compress_rice (in process, torchfits.read_subset beats CFITSIO direct: cutout_large_64) |
| cli_verify_mef | fitsverify | 11.59 | no torch import here: interpreter start (~20 ms) + CLI module imports (~65 ms, python -X importtime) + the --strict structural walk in Python (~35 ms) against fitsverify's C binary (~5 ms) | Python CLI floor; per-file cost amortises with `torchfits verify -J` over many files |
| cli_compress_rice | fpack | 5.40 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; the RICE encode itself is ~10 ms. fpack is a C binary (~16 ms total) | yes for 1.4.0: a Python process cannot start in a C binary's 15 ms; per-file cost amortises with `torchfits compress -J` over many files or `torchfits.write(compress=...)` in process |
| cli_decompress_rice | funpack | 4.89 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; funpack is a C binary (~17 ms) | yes for 1.4.0: same as cli_compress_rice |

## Comparators with no driver here

| comparator | why |
|---|---|
| STILTS | not on conda-forge (checked `pixi search stilts`); the decision limits comparators to conda-forge/PyPI packages. The jar and openjdk are fetchable, so a later release can add it as an opt-in lane |
| nom.tam.fits | Java, Maven-only; not on conda-forge or PyPI (outside the decision) |
| CCfits | conda-forge has ccfits 2.6, but a C++ driver needs a compiler toolchain in this env and CCfits is not in the 1.4.0 decision; CFITSIO direct covers the C ceiling it would measure |
| EleFits | not on conda-forge or PyPI |
| fitsio (Rust crate) / fitsrs | crates.io only (needs cargo); not on conda-forge or PyPI |
| FITSIO.jl | Julia package; outside the conda-forge/PyPI decision |

