# CANFAR lane suite

The matrix (`scripts/launch_canfar_matrix_tests.sh`) builds torchfits per
CPython and device and answers "does each interpreter compile and pass
torchfits?". This suite answers the rest: the corpus parity gates, the
upstream replays, the contract/surface/tour gates, the benchmarks that had no
lane, and the real-archive data paths. It installs a torchfits wheel
(`TORCHFITS_WHEEL`, latest PyPI release by default) and tests that; the
torchfits checkout it clones supplies the vendored CFITSIO, the example
gallery and torchfits' real-data tests, which the `real-data` lane runs in
that checkout's own dev env.

```bash
pixi run lanes-canfar                 # CPU session, every lane
pixi run lanes-canfar-gpu             # CPU + one H100 session for bench-gpu
bash scripts/launch_canfar_all_lanes.sh --lanes corpus,replay
```

One session runs the lanes in order, each under its own watchdog; a red lane
never stops the rest. Verdicts come from `[ OK ] lane=…` / `[FAIL] lane=…`
lines collected into `benchmarks_results/canfar_<run id>/<tag>/canfar_logs.txt`.

After every lane the session publishes its run directory to VOSpace
(`vos:sfabbro/torchfits-harness-lanes/<run id>-<tag>/`, `TORCHFITS_VOS_BASE`)
with its own certificate, because `/scratch` dies with the session; the launcher
fetches it into `benchmarks_results/<run id>-<tag>/`.

| Lane | What it proves |
|---|---|
| `corpus` | CI-tier corpus fetched and hash-verified, then manifest, parity, operation matrix, write parity, pure-CFITSIO oracle and astropy diff |
| `replay` | fitsio, astropy, CFITSIO, CCfits, EleFits, qfits, sfitsio behaviour replays |
| `contract` | bench-corpus, CLI suite, public surface, executed docs tour |
| `surface` | every exported symbol is mentioned by a test (exits 1 otherwise) |
| `coverage` | whole suite with line coverage of the installed wheel |
| `perf` | the `performance`-marked tests the matrix legs exclude |
| `examples` | torchfits example gallery plus the harness cooks |
| `real-data` | CFHT MegaCam/MegaPipe samples, torchfits real-data tests, harness real-archive reads |
| `bench-cpu` | `bench_corpus`, `bench_metadata`, `bench_arrow_tables`, `api_overhead` |
| `bench-ml` | DataLoader throughput |
| `bench-megacam` | cutouts, median stack, HTTP stream, science pipeline (bounded; `TORCHFITS_MEGACAM_FILES/HDUS`) |
| `cfitsio-direct` | pure-C CFITSIO microbench built against the vendored tree |
| `thread-sweep` | subject vs release on the `standard`-suite cases in `TORCHFITS_SWEEP_FILTER` (`TORCHFITS_SWEEP_BUDGET` seconds each) for each `TORCHFITS_SWEEP_THREADS` value of `TORCHFITS_SWEEP_VAR` (default the pool size), one session, with any `TORCHFITS_EXTRA_SUBJECTS` (`NAME:SPEC`, comma-separated; `git+URL@REF` is cloned, vendored and built once) interleaved (not in `all`) |
| `probe-where` | `scripts/probe_where.py` under the subject, the release and `TORCHFITS_EXTRA_SUBJECTS`: a `where` read with and without mmap and the column read it filters, per `TORCHFITS_SWEEP_THREADS` value; records the CPU model (not in `all`) |
| `probe-keep` | the same subjects and settings as `probe-where`, timing `where` at about 6%, 50% and 93% keep on float64 and int32 columns of 200k- and 1M-row tables (`probe_where.py --suite keep`): the scan's cost against its hit rate (not in `all`) |
| `probe-numa` | subject vs release on the `standard`-suite cases in `TORCHFITS_SWEEP_FILTER` (`TORCHFITS_SWEEP_BUDGET` seconds each) with the run pinned to each NUMA node's CPUs in turn and unpinned, `TORCHFITS_SWEEP_REPEATS` passes, one fixture set written from the first node: whether a per-process two-speed read follows where its threads run relative to the file's pages (not in `all`) |
| `probe-alloc` | the subject against astropy, fitsio and cfitsio (`bench_ab --peers`) on the `standard`-suite cases in `TORCHFITS_SWEEP_FILTER` and the `probe` suite (`loader_epoch_64` with the dataset's mmap `"auto"` and off), under glibc malloc as shipped, malloc keeping freed memory (`GLIBC_TUNABLES`, set in the lane) and `TORCHFITS_NUM_THREADS=1`, interleaved, `TORCHFITS_SWEEP_REPEATS` passes: whether a CANFAR-only loss to fitsio is page-fault and unmap churn, the dataset's mmap, or the thread pool (not in `all`) |
| `probe-cutout` | `cutout_large_64` under each `TORCHFITS_SUBSET_ONESHOT` value in `TORCHFITS_SWEEP_THREADS` (a probe build's one-shot cutout read: `0` whole-image map with `WILLNEED`, `1` map without advice, `2` row preads, `3` `fits_read_subset`), then the `standard`-suite cases in `TORCHFITS_SWEEP_FILTER`, for the subject, `TORCHFITS_EXTRA_SUBJECTS` and astropy, fitsio and cfitsio (`bench_ab --peers`), `TORCHFITS_SWEEP_REPEATS` passes, each with `scripts/probe_cutout.py` under every subject (the cutout and a small read split into open, read and checks against fitsio, and single system calls timed on the host); `strace -c` counts when the image has strace; records the kernel, transparent huge pages and the scratch file system (not in `all`) |
| `probe-arc` | `scripts/probe_arc.py`: cutouts of a 1.6 GB float32 mosaic kept in `TFH_ARC_PROBE_DIR` (`/arc/projects/astroai/tfh-bench/arcprobe`, CephFS) and of a copy on `/scratch`: a full-width 88 MiB band and 2048, 256 and 64 pixel windows, cold (pages dropped with `posix_fadvise`) and warm, each read in a fresh process, by `read_subset`, `open_subset_reader`, fitsio, astropy (section, memmap) and plain preads (one span, 8 concurrent span parts, per row, per row on 8 threads); `TORCHFITS_EXTRA_SUBJECTS` run the two torchfits arms; records the kernel and both mounts (not in `all`) |
| `probe-table` | `scripts/probe_table.py`: the scorecard's full table read (`table_large_read`, 200k rows x 8 columns) per call with its minor and major page faults, in fresh processes under four glibc allocator settings (default, heap only, every large block freshly mapped, `glibc.malloc.hugetlb=1`), interleaved; also times faulting in a fresh 8.4 MB buffer; `TORCHFITS_EXTRA_SUBJECTS` run every setting; records the kernel, glibc and transparent hugepage settings (not in `all`) |
| `probe-solo` | the `standard` suite with page faults per call (`TFH_AB_RUSAGE=1`, `metrics.csv`) for the subject alone, the release alone, then both, `TORCHFITS_SWEEP_REPEATS` passes (default 2), `TORCHFITS_SWEEP_BUDGET` s per case (default 8), optional `TORCHFITS_SWEEP_FILTER`; the cgroup's `cpu.stat` around each run (not in `all`) |
| `probe-range` | `scripts/probe_range.py`: a cold partial read of HDU 1 of a 224 MB public HST file on S3 per range-fetch setting (workers x GET size) and a whole-object `stage()`, each in a fresh process with fresh caches, interleaved, `TORCHFITS_SWEEP_REPEATS` passes (default 4); in the remote env (not in `all`) |
| `remote` | uploads the remote tier to VOSpace and `/arc/projects/astroai/tfh-bench`, then times torchfits against vcp/vos and cp/rsync staging into `/scratch` (`canfar_remote_lane.sh`); S3 through public STScI open data on AWS, read anonymously (`pub_*`, on by default; no keys); a private bucket only if `TFH_REMOTE_S3_BUCKET` and its keys are set (not in `all`) |
| `bench-gpu` | GPU memory suite and the dark→blank denoiser (GPU session only) |

## Data on the scratch volume

Every artifact and every downloaded byte lives under `TORCHFITS_DATA_ROOT`
(default `/scratch/torchfits-data`): corpus, CFHT samples, calibration frames,
the torchfits checkout, the zlib prefix and the pixi/pip caches. Nothing is
written under `$HOME`, because `/arc/home` is shared and a stale `~/.local`
poisons later sessions.

On the runs below `/scratch` behaved as **per-session** scratch: each session
re-cloned the checkout and re-fetched the corpus and the 3.3 GB MegaCam samples.
Point `TORCHFITS_DATA_ROOT` at a mounted project volume if one is available and
the fetch should be paid once.

## Results, 2026-10-24 (torchfits 1.3.0; not yet re-run on 1.4.0rc3)

| Lane | Session | Seconds |
|---|---|---|
| corpus (with the oracle built) | `oyaoje9y` | 35 |
| replay, contract, surface, perf, examples, bench-cpu, bench-ml | `eow4e6y7` | 5–70 |
| coverage — 2690 passed, 89 skipped, 5 xfailed, 75% of 14376 statements | `z1950272` | 295 |
| real-data | `bghihf8v` | 450 |
| bench-megacam | `piy5yr7y` | 606 |
| cfitsio-direct | `oyaoje9y` | 35 |
| bench-gpu (H100 NVL, `cuda True`) | `xou7sx5m` | 326 |

## GPU pack (one session, every GPU workload)

GPU slices are few (40 GB MIG instances), so a release's GPU work runs in one
session: `TORCHFITS_BENCH_MODE=pack bash scripts/launch_canfar_gpu_bench.sh`
(`scripts/canfar_gpu_pack.sh`). Set `TORCHFITS_WHEEL` (the release's
manylinux x86_64 wheel), `TORCHFITS_REF` (its tag: the CUDA tests and the
training-loop example come from that checkout) and
`TORCHFITS_GIT_URL=https://github.com/sfabbro/torchfits-harness.git` until
the harness PR is merged. Order: the torchfits CUDA test files and the
harness device smoke (untimed, overlapping the ~8 GB CFHT download), then the
timed benches one at a time: transports, `bench_training_loop --size gpu`,
the exhaustive CUDA matrix, the ML loader, the four CFHT benches, GPU memory.
Each step is copied to `/arc/home/<user>/torchfits-gpu-bench/<run id>/` when
it ends; `pack_summary.txt` has one line per step and `gpu_samples.csv` the
10 s GPU timeline. `TORCHFITS_PACK_STEPS=a,b` runs a subset.

- Never run two timed benches at once on a slice, or while the download
  runs: they perturb each other's timings.
- The scorecard is CPU work and runs in a CPU session (`noise-floor` then
  `scorecard` lanes), not on the GPU slice.
- Compare like with like. A candidate built in the session from source is
  scored against the release built the same way:
  `TORCHFITS_SCORECARD_RELEASE=git+https://github.com/astroai/torchfits@v1.4.0`.
  Every lane that times the release (`scorecard`, `thread-sweep`, the
  `probe-*` lanes) builds the release once per run. Do not use the PyPI wheel
  there. On one node (2026-12-12, `probe-cutout`) the 1.4.0 wheel ran about
  7 % faster than both the candidate and 1.4.0 built in the session, on every
  operation including single system calls. Against the wheel, the candidate
  would show that 7 % as a regression. Wheels are compared with wheels: a
  release candidate's CI wheels against the last release's.
- `TFH_AB_RUSAGE=1`, passed to the launcher, reaches the session: every
  bench_ab run there (the noise floor and the scorecard too) then records
  each call's minor and major page faults, outside the timed interval, in
  its `metrics.csv`.

## Rules

- A skipped oracle test is a failure: the `corpus` lane builds zlib and vendors CFITSIO, and fails if the oracle cannot be built.
- Put the environment's `bin/` on PATH, or `test_tour.py` cannot find the console script.
- On a GPU session, install the CUDA torch with `--force-reinstall`, or pip keeps the CPU build and the leg reports `cuda False`.
- The denoiser needs `fetch_cfht_calib_frames.sh` first; without the calibration frames it writes zero rows and exits 0.

## MPS lane (this Mac only)

`pixi run mps-lane` / `bash scripts/mps_lane.sh`. No CANFAR image has an MPS
device, and every `device.type == "mps"` branch in `torchfits/transforms`
(base, helpers, mask, rgb) is reachable only on Apple silicon.

The lane compares `read(..., device="mps")` and the transforms with MPS dtype
branches against the CPU float64 result (tolerance `TORCHFITS_MPS_TOL`, default
2e-3), checks the result stays on `mps` and stays float32, runs the torchfits
files that carry those branches, and benchmarks the DataLoader on the device.
It fails if that benchmark silently falls back to CPU.

2026-10-24 on this Mac (torchfits 1.3.0, torch 2.14.1; not yet re-run on
1.4.0rc3): 13 parity checks pass, `max rel` 1.6e-07 for the stretches, 274
tests pass, DataLoader runs on MPS.
torchfits' `tests/test_io.py` points at a `tests/test_mps.py` that does not
exist, so this lane is the only MPS device-placement check.
