# torchfits performance scorecard

Run `scorecard_linux_x86_64_bench_rc1h-bench-a_20261213_071023` (standard suite, profile full), 2026-12-13T07:18:09+0000, Linux x86_64, 270.7 s. Candidate: torchfits 1.4.1rc1 (this env), torch 2.14.1.
Comparators: astropy 8.0.3; cfitsio 4.06 (libcfitsio.so.4.6.4); fitsio 1.4.2; fitsverify CFITSIO 4.06 (libcfitsio.so.4.6.4); fpack 1.7.0 (Dec 2013) CFITSIO version 4.060; funpack 1.7.0 (Dec 2013) CFITSIO version 4.060; imcopy CFITSIO 4.06 (libcfitsio.so.4.6.4).
Release `r1.4.0`: torchfits 1.4.0 (/scratch/torchfits-harness/bench_rc1h-bench-a_20261213_071023/_wheels/release/torchfits-1.4.0-cp312-abi3-linux_x86_64.whl).

Verdicts: ratio = torchfits time / comparator time (below 1: torchfits faster), 95 % CI paired by round; **loss** when the ratio exceeds 1 + floor and the CI lies above 1, **win** when it is below 1 / (1 + floor) and the CI lies below 1, **tie** otherwise. Noise floor: `/scratch/torchfits-harness/bench_rc1h-bench-a_20261213_071023/gate-noise-floor-linux-x86_64.csv` (same-session floors) × 1.5, never below 5%; cases the floor file has not measured use their domain's 90th percentile.

## Summary

30 cases scored against the fastest comparator: **22 win, 4 tie, 4 loss**; geomean ratio 0.586.

## Per comparator

| comparator | cases | win | tie | loss | not run | geomean ratio |
|---|---|---|---|---|---|---|
| astropy | 26 | 26 | 0 | 0 | 0 | 0.097 |
| cfitsio | 25 | 21 | 4 | 0 | 0 | 0.372 |
| fitsio | 25 | 22 | 3 | 0 | 0 | 0.236 |
| fitsverify | 1 | 0 | 0 | 1 | 0 | 11.731 |
| fpack | 1 | 0 | 0 | 1 | 0 | 5.307 |
| funpack | 1 | 0 | 0 | 1 | 0 | 4.949 |
| imcopy | 1 | 0 | 0 | 1 | 0 | 12.349 |

## Per case (torchfits vs the fastest comparator)

| case | what | torchfits | fastest comparator | its time | ratio | 95% CI | floor | verdict |
|---|---|---|---|---|---|---|---|---|
| cli_header_300 | print a 300-card header (astropy fitsheader) | 164 ms | astropy | 421 ms | 0.389 | 0.38–0.40 | 5% | win |
| compressed_gzip2_int32 | GZIP_2 512x512 int32 | 1.84 ms | cfitsio | 7.92 ms | 0.232 | 0.21–0.25 | 21% | win |
| compressed_hcompress_int16 | HCOMPRESS_1 512x512 int16 | 3 ms | cfitsio | 15.4 ms | 0.194 | 0.16–0.27 | 13% | win |
| compressed_rice_int16 | RICE_1 1024x1024 int16 | 2.08 ms | fitsio | 15.3 ms | 0.136 | 0.11–0.16 | 9% | win |
| compressed_write_gzip2_int16 | write GZIP_2 512x512 int16 | 11 ms | fitsio | 46.4 ms | 0.237 | 0.22–0.27 | 23% | win |
| compressed_write_rice_int16 | write RICE_1 1024x1024 int16 | 13.9 ms | fitsio | 24.4 ms | 0.571 | 0.52–0.63 | 22% | win |
| cutout_large_64 | 64x64 cutout of 2048x2048 float32 | 95.9 µs | cfitsio | 163 µs | 0.588 | 0.56–0.64 | 11% | win |
| cutout_rice_100 | 100x100 cutout of RICE 1024x1024 int16 | 476 µs | fitsio | 1.59 ms | 0.299 | 0.26–0.32 | 7% | win |
| header_300_cards | primary header, 300 cards | 16.7 µs | cfitsio | 107 µs | 0.155 | 0.12–0.17 | 29% | win |
| image_cube_float32 | 16x256x256 float32 cube | 1.01 ms | cfitsio | 1.51 ms | 0.668 | 0.55–0.70 | 80% | tie |
| image_large_float32 | 2048x2048 float32 (16 MB) | 5.8 ms | cfitsio | 7.2 ms | 0.806 | 0.72–0.87 | 5% | win |
| image_medium_float32 | 1024x1024 float32 | 709 µs | cfitsio | 1.09 ms | 0.648 | 0.52–0.69 | 18% | win |
| image_medium_uint8 | 1024x1024 uint8 | 190 µs | cfitsio | 167 µs | 1.141 | 0.91–1.37 | 46% | tie |
| image_mef_ext5 | MEF, read extension 5 of 8 | 72.5 µs | cfitsio | 133 µs | 0.547 | 0.47–0.63 | 33% | win |
| image_scaled_int16 | 1024x1024 int16, BSCALE/BZERO | 490 µs | cfitsio | 1.76 ms | 0.279 | 0.25–0.32 | 5% | win |
| image_small_int16 | 64x64 int16 | 23.2 µs | fitsio | 32.3 µs | 0.719 | 0.69–0.72 | 60% | tie |
| image_write_float32 | write 1024x1024 float32 | 6.5 ms | cfitsio | 6.34 ms | 1.026 | 0.87–1.19 | 5% | tie |
| loader_epoch_64 | DataLoader epoch, 64 x 64x64 float32 files | 2.32 ms | fitsio | 2.93 ms | 0.792 | 0.79–0.80 | 18% | win |
| loader_workers_rice | DataLoader epoch, 4 persistent workers, 16 RICE 1024x1024 int16 files | 61.7 ms | cfitsio | 116 ms | 0.531 | 0.45–0.54 | 26% | win |
| table_large_projection | 200k rows, 2 of 8 cols | 875 µs | astropy | 7.21 ms | 0.121 | 0.11–0.14 | 19% | win |
| table_large_read | 200k rows x 8 cols | 1.63 ms | cfitsio | 6.43 ms | 0.253 | 0.22–0.33 | 66% | win |
| table_large_rows | 1k-row window of 200k | 89.8 µs | cfitsio | 181 µs | 0.496 | 0.47–0.55 | 8% | win |
| table_large_where | where MAG > 25 (~8% keep) on 200k rows | 1.33 ms | astropy | 7.57 ms | 0.175 | 0.16–0.20 | 31% | win |
| table_narrow_read | 100k rows x 4 narrow cols | 282 µs | cfitsio | 587 µs | 0.481 | 0.41–0.57 | 25% | win |
| table_small_projection | 1k rows, 2 of 8 cols | 58 µs | fitsio | 211 µs | 0.274 | 0.22–0.34 | 31% | win |
| table_small_read | 1k rows x 8 cols | 85.4 µs | cfitsio | 173 µs | 0.494 | 0.45–0.57 | 19% | win |
| cli_verify_mef | standard conformance of a 9-HDU MEF (fitsverify) | 177 ms | fitsverify | 15.1 ms | 11.731 | 11.55–11.95 | 5% | **loss** |
| cli_compress_rice | compress 1024x1024 int16 to RICE_1 (fpack) | 277 ms | fpack | 52.3 ms | 5.307 | 5.15–5.59 | 6% | **loss** |
| cli_decompress_rice | expand RICE_1 1024x1024 int16 (funpack) | 256 ms | funpack | 51.7 ms | 4.949 | 4.89–5.11 | 5% | **loss** |
| cli_cutout_large | 256x256 cutout of 2048x2048 float32 to a file (imcopy) | 249 ms | imcopy | 20.2 ms | 12.349 | 11.73–13.41 | 5% | **loss** |

## Earlier releases

Candidate against each release (win = the candidate is faster).

| release | version | cases | win | tie | regression | geomean ratio |
|---|---|---|---|---|---|---|
| r1.4.0 | 1.4.0 | 30 | 2 | 27 | 1 | 0.979 |

Regressions beyond the noise floor:

| release | case | release time | candidate | ratio | verdict |
|---|---|---|---|---|---|
| r1.4.0 | table_large_rows | 80.8 µs | 89.8 µs | 1.112 | loss |

## Deficits

Every case torchfits loses beyond the noise floor, against any comparator; causes and accepted reasons come from `benchmarks/baselines/deficit_causes.json`.

| case | vs | ratio | measured cause | accepted reason |
|---|---|---|---|---|
| cli_cutout_large | imcopy | 12.35 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; imcopy reads the 256x256 section in ~7 ms | yes for 1.4.0: same as cli_compress_rice (in process, torchfits.read_subset beats CFITSIO direct: cutout_large_64) |
| cli_verify_mef | fitsverify | 11.73 | no torch import here: interpreter start (~20 ms) + CLI module imports (~65 ms, python -X importtime) + the --strict structural walk in Python (~35 ms) against fitsverify's C binary (~5 ms) | Python CLI floor; per-file cost amortises with `torchfits verify -J` over many files |
| cli_compress_rice | fpack | 5.31 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; the RICE encode itself is ~10 ms. fpack is a C binary (~16 ms total) | yes for 1.4.0: a Python process cannot start in a C binary's 15 ms; per-file cost amortises with `torchfits compress -J` over many files or `torchfits.write(compress=...)` in process |
| cli_decompress_rice | funpack | 4.95 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; funpack is a C binary (~17 ms) | yes for 1.4.0: same as cli_compress_rice |

## Comparators with no driver here

| comparator | why |
|---|---|
| STILTS | not on conda-forge (checked `pixi search stilts`); the decision limits comparators to conda-forge/PyPI packages. The jar and openjdk are fetchable, so a later release can add it as an opt-in lane |
| nom.tam.fits | Java, Maven-only; not on conda-forge or PyPI (outside the decision) |
| CCfits | conda-forge has ccfits 2.6, but a C++ driver needs a compiler toolchain in this env and CCfits is not in the 1.4.0 decision; CFITSIO direct covers the C ceiling it would measure |
| EleFits | not on conda-forge or PyPI |
| fitsio (Rust crate) / fitsrs | crates.io only (needs cargo); not on conda-forge or PyPI |
| FITSIO.jl | Julia package; outside the conda-forge/PyPI decision |

