# torchfits performance scorecard

Run `scorecard_linux_x86_64_bench_rc1c-bench-b_20261213_050021` (standard suite, profile full), 2026-12-13T05:07:48+0000, Linux x86_64, 272.3 s. Candidate: torchfits 1.4.1rc1 (this env), torch 2.14.1.
Comparators: astropy 8.0.3; cfitsio 4.06 (libcfitsio.so.4.6.4); fitsio 1.4.2; fitsverify CFITSIO 4.06 (libcfitsio.so.4.6.4); fpack 1.7.0 (Dec 2013) CFITSIO version 4.060; funpack 1.7.0 (Dec 2013) CFITSIO version 4.060; imcopy CFITSIO 4.06 (libcfitsio.so.4.6.4).
Release `r1.4.0`: torchfits 1.4.0 (/scratch/torchfits-harness/bench_rc1c-bench-b_20261213_050021/_wheels/release/torchfits-1.4.0-cp312-abi3-linux_x86_64.whl).

Verdicts: ratio = torchfits time / comparator time (below 1: torchfits faster), 95 % CI paired by round; **loss** when the ratio exceeds 1 + floor and the CI lies above 1, **win** when it is below 1 / (1 + floor) and the CI lies below 1, **tie** otherwise. Noise floor: `/scratch/torchfits-harness/bench_rc1c-bench-b_20261213_050021/gate-noise-floor-linux-x86_64.csv` (same-session floors) × 1.5, never below 5%; cases the floor file has not measured use their domain's 90th percentile.

## Summary

30 cases scored against the fastest comparator: **21 win, 4 tie, 5 loss**; geomean ratio 0.784.

## Per comparator

| comparator | cases | win | tie | loss | not run | geomean ratio |
|---|---|---|---|---|---|---|
| astropy | 26 | 26 | 0 | 0 | 0 | 0.112 |
| cfitsio | 25 | 20 | 4 | 1 | 0 | 0.550 |
| fitsio | 25 | 24 | 1 | 0 | 0 | 0.271 |
| fitsverify | 1 | 0 | 0 | 1 | 0 | 11.774 |
| fpack | 1 | 0 | 0 | 1 | 0 | 5.424 |
| funpack | 1 | 0 | 0 | 1 | 0 | 5.202 |
| imcopy | 1 | 0 | 0 | 1 | 0 | 11.487 |

## Per case (torchfits vs the fastest comparator)

| case | what | torchfits | fastest comparator | its time | ratio | 95% CI | floor | verdict |
|---|---|---|---|---|---|---|---|---|
| cli_header_300 | print a 300-card header (astropy fitsheader) | 174 ms | astropy | 469 ms | 0.370 | 0.36–0.37 | 5% | win |
| compressed_gzip2_int32 | GZIP_2 512x512 int32 | 2.34 ms | cfitsio | 5.88 ms | 0.397 | 0.38–0.41 | 5% | win |
| compressed_hcompress_int16 | HCOMPRESS_1 512x512 int16 | 5.01 ms | cfitsio | 11.2 ms | 0.448 | 0.43–0.45 | 6% | win |
| compressed_rice_int16 | RICE_1 1024x1024 int16 | 3.03 ms | cfitsio | 12.3 ms | 0.247 | 0.24–0.25 | 5% | win |
| compressed_write_gzip2_int16 | write GZIP_2 512x512 int16 | 16.6 ms | cfitsio | 34.5 ms | 0.481 | 0.45–0.49 | 8% | win |
| compressed_write_rice_int16 | write RICE_1 1024x1024 int16 | 18.8 ms | cfitsio | 19.2 ms | 0.976 | 0.95–1.10 | 10% | tie |
| cutout_large_64 | 64x64 cutout of 2048x2048 float32 | 99.7 µs | cfitsio | 114 µs | 0.871 | 0.82–0.90 | 5% | win |
| cutout_rice_100 | 100x100 cutout of RICE 1024x1024 int16 | 569 µs | cfitsio | 1.2 ms | 0.473 | 0.39–0.48 | 5% | win |
| header_300_cards | primary header, 300 cards | 17.6 µs | cfitsio | 71.2 µs | 0.247 | 0.21–0.25 | 26% | win |
| image_cube_float32 | 16x256x256 float32 cube | 1.25 ms | cfitsio | 1.42 ms | 0.881 | 0.80–0.90 | 5% | win |
| image_large_float32 | 2048x2048 float32 (16 MB) | 7.33 ms | cfitsio | 8.23 ms | 0.890 | 0.84–0.92 | 6% | win |
| image_medium_float32 | 1024x1024 float32 | 1.24 ms | cfitsio | 1.37 ms | 0.910 | 0.88–0.94 | 5% | win |
| image_medium_uint8 | 1024x1024 uint8 | 230 µs | cfitsio | 212 µs | 1.085 | 0.96–1.12 | 5% | tie |
| image_mef_ext5 | MEF, read extension 5 of 8 | 70.9 µs | cfitsio | 92.2 µs | 0.769 | 0.72–0.79 | 5% | win |
| image_scaled_int16 | 1024x1024 int16, BSCALE/BZERO | 459 µs | cfitsio | 1.29 ms | 0.357 | 0.29–0.37 | 5% | win |
| image_small_int16 | 64x64 int16 | 39.3 µs | cfitsio | 33.6 µs | 1.172 | 0.85–1.20 | 15% | tie |
| image_write_float32 | write 1024x1024 float32 | 6.3 ms | cfitsio | 5.57 ms | 1.131 | 1.05–1.22 | 12% | **loss** |
| loader_epoch_64 | DataLoader epoch, 64 x 64x64 float32 files | 3.66 ms | cfitsio | 3.49 ms | 1.046 | 0.82–1.11 | 5% | tie |
| loader_workers_rice | DataLoader epoch, 4 persistent workers, 16 RICE 1024x1024 int16 files | 75 ms | cfitsio | 132 ms | 0.570 | 0.56–0.59 | 7% | win |
| table_large_projection | 200k rows, 2 of 8 cols | 1.04 ms | astropy | 7.17 ms | 0.145 | 0.13–0.15 | 18% | win |
| table_large_read | 200k rows x 8 cols | 2.98 ms | cfitsio | 8.13 ms | 0.367 | 0.36–0.38 | 81% | win |
| table_large_rows | 1k-row window of 200k | 89.7 µs | cfitsio | 116 µs | 0.773 | 0.73–0.80 | 5% | win |
| table_large_where | where MAG > 25 (~8% keep) on 200k rows | 1.91 ms | astropy | 7.57 ms | 0.252 | 0.24–0.27 | 10% | win |
| table_narrow_read | 100k rows x 4 narrow cols | 362 µs | cfitsio | 626 µs | 0.578 | 0.56–0.59 | 9% | win |
| table_small_projection | 1k rows, 2 of 8 cols | 55.9 µs | cfitsio | 178 µs | 0.313 | 0.30–0.32 | 6% | win |
| table_small_read | 1k rows x 8 cols | 84.9 µs | cfitsio | 116 µs | 0.731 | 0.69–0.75 | 5% | win |
| cli_verify_mef | standard conformance of a 9-HDU MEF (fitsverify) | 183 ms | fitsverify | 15.6 ms | 11.774 | 11.08–12.17 | 5% | **loss** |
| cli_compress_rice | compress 1024x1024 int16 to RICE_1 (fpack) | 294 ms | fpack | 54.2 ms | 5.424 | 5.25–5.68 | 5% | **loss** |
| cli_decompress_rice | expand RICE_1 1024x1024 int16 (funpack) | 277 ms | funpack | 53.3 ms | 5.202 | 5.04–5.26 | 5% | **loss** |
| cli_cutout_large | 256x256 cutout of 2048x2048 float32 to a file (imcopy) | 264 ms | imcopy | 23 ms | 11.487 | 11.28–11.70 | 5% | **loss** |

## Earlier releases

Candidate against each release (win = the candidate is faster).

| release | version | cases | win | tie | regression | geomean ratio |
|---|---|---|---|---|---|---|
| r1.4.0 | 1.4.0 | 30 | 1 | 21 | 8 | 1.088 |

Regressions beyond the noise floor:

| release | case | release time | candidate | ratio | verdict |
|---|---|---|---|---|---|
| r1.4.0 | compressed_hcompress_int16 | 4.61 ms | 5.01 ms | 1.088 | loss |
| r1.4.0 | cutout_large_64 | 71.4 µs | 99.7 µs | 1.396 | loss |
| r1.4.0 | image_mef_ext5 | 52.2 µs | 70.9 µs | 1.359 | loss |
| r1.4.0 | loader_epoch_64 | 2.68 ms | 3.66 ms | 1.364 | loss |
| r1.4.0 | table_large_projection | 792 µs | 1.04 ms | 1.309 | loss |
| r1.4.0 | table_large_read | 1.36 ms | 2.98 ms | 2.191 | loss |
| r1.4.0 | table_large_where | 1.71 ms | 1.91 ms | 1.115 | loss |
| r1.4.0 | table_small_projection | 40.5 µs | 55.9 µs | 1.378 | loss |

## Deficits

Every case torchfits loses beyond the noise floor, against any comparator; causes and accepted reasons come from `benchmarks/baselines/deficit_causes.json`.

| case | vs | ratio | measured cause | accepted reason |
|---|---|---|---|---|
| cli_verify_mef | fitsverify | 11.77 | no torch import here: interpreter start (~20 ms) + CLI module imports (~65 ms, python -X importtime) + the --strict structural walk in Python (~35 ms) against fitsverify's C binary (~5 ms) | Python CLI floor; per-file cost amortises with `torchfits verify -J` over many files |
| cli_cutout_large | imcopy | 11.49 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; imcopy reads the 256x256 section in ~7 ms | yes for 1.4.0: same as cli_compress_rice (in process, torchfits.read_subset beats CFITSIO direct: cutout_large_64) |
| cli_compress_rice | fpack | 5.42 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; the RICE encode itself is ~10 ms. fpack is a C binary (~16 ms total) | yes for 1.4.0: a Python process cannot start in a C binary's 15 ms; per-file cost amortises with `torchfits compress -J` over many files or `torchfits.write(compress=...)` in process |
| cli_decompress_rice | funpack | 5.20 | Python CLI floor (torchfits 1.4.0rc3, python -X importtime): interpreter start (~10 ms) + imports (~80 ms: numpy ~32 ms, torchfits.cli.common ~14 ms, the torchfits I/O layer and _C ~15 ms; subcommand modules load lazily and torch is never imported) = ~0.1 s per process before any work; funpack is a C binary (~17 ms) | yes for 1.4.0: same as cli_compress_rice |
| image_write_float32 | cfitsio | 1.13 | cause not measured yet | — |

## Comparators with no driver here

| comparator | why |
|---|---|
| STILTS | not on conda-forge (checked `pixi search stilts`); the decision limits comparators to conda-forge/PyPI packages. The jar and openjdk are fetchable, so a later release can add it as an opt-in lane |
| nom.tam.fits | Java, Maven-only; not on conda-forge or PyPI (outside the decision) |
| CCfits | conda-forge has ccfits 2.6, but a C++ driver needs a compiler toolchain in this env and CCfits is not in the 1.4.0 decision; CFITSIO direct covers the C ceiling it would measure |
| EleFits | not on conda-forge or PyPI |
| fitsio (Rust crate) / fitsrs | crates.io only (needs cargo); not on conda-forge or PyPI |
| FITSIO.jl | Julia package; outside the conda-forge/PyPI decision |

