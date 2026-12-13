# Benchmarks

> Run these from a torchfits-harness checkout. Install a torchfits wheel
> (`pixi run subject <wheel>`, or `pixi run subject-local` for a sibling
> `../torchfits` checkout); pixi does not lock or restore torchfits. The
> comparison environment is the default Pixi env: `pixi run bench-fits`,
> `pixi run bench-all`, `pixi run bench-cpp`.

> **Headline: torchfits 1.4.0.** Five full-profile scorecards measured the
> 1.4.0rc4 wheels built from aee97b6b, the code tagged 1.4.0 (the release
> commit changes only version strings and the changelog), so the candidate is
> reported as torchfits 1.4.0rc4 on every page. Against fitsio, torchfits
> wins all 25 cases on the GitHub Linux x86_64 and aarch64 runners, 24 of 25
> on macOS arm64, and 23 and 24 of 25 in two CANFAR sessions; the rest are
> ties. Against astropy it wins all 26 cases on every host but macOS. There
> it ties a 4 MB float32 write, which is faster at the median (4.17 against
> 5.48 ms) but noisy on a laptop disk. Against CFITSIO called directly it wins
> 21-24 of 25 and loses none. The only losses are four single CLI invocations
> against C binaries (fpack, funpack, imcopy, fitsverify), where the Python
> process floor (~0.1 s) dominates. No case regressed against torchfits 1.3.3
> on GitHub, on macOS or in CANFAR session B. Session A flags four, on a node
> that was slower for every library
> ([1.4.0 release scorecards](#release-scorecards)).
>
> **1.4.1rc1 against 1.4.0.** Four CANFAR sessions scored torchfits
> `0904a90a` and the release head `11f36bdc`, so the candidate is reported
> as torchfits 1.4.1rc1 there. No case is slower than 1.4.0 in more than one
> session; at `11f36bdc`, one case flags in one session (1.11x). Locally, in
> interleaved processes, the two releases are within 2% on the table reads
> and writes those sessions flagged
> ([1.4.1rc1 scorecards](#release-scorecards-141)).

The benchmarks compare FITS **tensor** I/O (IMAGE HDUs, 1D–4D) and FITS
**table** I/O in torchfits with astropy, fitsio and CFITSIO, on CPU and GPU.
Every result on this page names the torchfits version it measured: the
scorecards, the remote lane and the multi-host exhaustive runs measured the
1.4.0 code (wheels reporting 1.4.0rc4); the remote lane's 1.3.3 run is kept
as the baseline 1.4's remote work started from.

## How to read this page

| If you want… | Jump to |
|---|---|
| How a verdict is reached | [Methodology](#methodology) |
| The current release evidence | [Scorecard](#scorecard) |
| Remote and cached fetching (HTTP, S3, VOSpace, `$PROJECT`) | [Remote lane](#remote-lane) |
| Bit-exact parity and written-file checks | [Correctness checks](#correctness-checks) |
| Reproduce numbers | [Reproducing](#reproducing) |
| The 1.4.0 scorecards, host by host | [1.4.0 release scorecards](#release-scorecards) |
| 1.4.1rc1 against 1.4.0 on CANFAR | [1.4.1rc1 scorecards](#release-scorecards-141) |
| Per-transport, highlight and deficit tables (torchfits 1.4.0) | [Multi-host exhaustive runs](#multi-host-exhaustive-runs) |

## Comparison targets

| Domain | torchfits API | Compared against |
|---|---|---|
| Tensor (IMAGE HDU) | `read` / `read_tensor` / `write` | `astropy.io.fits`, `fitsio`, CFITSIO direct |
| Table (dataframe) | `torchfits.table` | `astropy.io.fits`, `fitsio`, CFITSIO direct |
| Command line | `torchfits compress`, `decompress`, `verify --strict`, `cutout`, `header` | `fpack`, `funpack`, `fitsverify`, `imcopy`, astropy `fitsheader` |
| Earlier releases | every case | torchfits 1.0.0 … latest from PyPI |

### Comparators {#comparators}

Comparators are what conda-forge or PyPI install into this environment.
`pixi run comparators` prints the live table (versions, and why anything is
missing on the host):

| Comparator | Driver | Cases |
|---|---|---|
| astropy | `astropy.io.fits` in process; `fitsheader` for the CLI case | every in-process case, `cli_header_300` |
| fitsio | in process | every in-process case |
| CFITSIO direct | `benchmarks/cfitsio_ctypes.py`: the conda-forge `libcfitsio` called through `ctypes` (`ffopen`, `ffgpv`, `ffgsv`, `ffgtbb`, `ffgcv`, `fffrow`, `ffppr`...), no wrapper library: the raw ceiling | every in-process case (`cfitsio` arm); headers return the raw card string |
| fpack / funpack | one process per call, like `torchfits compress`/`decompress` | `cli_compress_rice`, `cli_decompress_rice` |
| fitsverify | one process per call, like `torchfits verify --strict` | `cli_verify_mef` |
| imcopy (CFITSIO) | image section `file[x1:x2,y1:y2]` | `cli_cutout_large` |
| torchfits releases | `bench-ab --subject r123=torchfits==1.2.3` | every case |

Not available, and listed in every `bench-ab --peers` meta and scorecard
rather than skipped silently: STILTS (not on conda-forge), nom.tam.fits
(Maven only), CCfits (on conda-forge, but needs a C++ toolchain; CFITSIO
direct is the C ceiling it would measure), EleFits,
the Rust `fitsio`/`fitsrs` crates and FITSIO.jl.

The `cli` cases time whole processes on both sides: interpreter start-up and
`import torchfits` are what a shell user pays, so they count.

**Earlier releases.** `bench-ab --subject NAME=torchfits==X.Y.Z` installs that
release from PyPI into its own venv under `<output-dir>/_subjects/`
(`--system-site-packages` over this env, `pip --no-deps`); an exact pin is
installed once and reused. Releases 1.0–1.2 were built against torch 2.13
and refuse to import under another minor: when the release's
`Requires-Dist: torch` excludes this env's torch, the matching CPU wheel is
installed into that venv only, from `TORCHFITS_BENCH_TORCH_INDEX` (default
`https://download.pytorch.org/whl/cpu`), and `meta.json` records it. A case a
release has no API for is `SKIPPED` with the reason.

## Methodology

Each case measures median wall-clock time over multiple repetitions, plus
**peak process RSS** (and peak CUDA alloc when on CUDA). Performance ranking is
**time-based**; RSS is reported alongside times.

Cases are grouped into two families:

- **default** — high-level API (`torchfits.read` / `table.read`, etc.).
- **specialized** — `torchfits_specialized` methods (open-once handle /
  `open_subset_reader` paths). Empty specialized cells mean that path was not
  measured for the case.

Fairness controls:

- Rows with mismatched mmap behavior are marked `SKIPPED` and excluded from
  rankings.
- **Why fitsio has no mmap rows:** fitsio does not expose a comparable mmap
  toggle. Under `mmap_target=on` / `strict_mmap_fairness`, fitsio rows are
  non-comparable and show as skipped in transport tables (see
  `scripts/render_bench_iopath_table.py`).
- Warm-cache and cold-cache profiles are kept separate.

### Noise, confidence intervals and verdicts

A single run with a few repeats is not evidence on a shared machine: during
the 1.4 RC evaluation two `bench-all` runs of the same build differed by
geomean 1.013 (fits) and 1.039 (fitstable), with 49 cases more than 15 %
apart. Every comparison therefore follows these rules.

1. **Interleave.** `pixi run bench-ab` times every arm of a case (each
   torchfits subject, and astropy and fitsio with `--peers`) in one session,
   in rounds of one batch per arm whose order reverses every round
   (A B, B A). Each torchfits subject runs in its own worker process from its
   own venv (the wheel installed with `pip --no-deps` over this env), so two
   releases are compared minutes apart, not hours.
2. **Warm up.** Two untimed calls per arm, then batches sized from the
   measured median (about 10 ms of calls) so tiny cases are not dominated by
   per-call overhead. Fixtures are local and page-cache warm.
3. **Sample until the CI is tight.** At least 6 rounds (8 in the gate), then
   until the 95 % CI of every arm's median is within ±2 % (`--ci-target`) or
   the case budget is spent. Every sample is kept with its round in
   `samples.csv.gz`. `bench-all --ci-target 0.03` applies the same rule to the
   full matrix.
4. **Measure the noise floor.** `pixi run bench-noise-floor` runs two
   sessions, each with two copies of one build, and records per case the
   largest same-build effect `within` one session (the floor for paired
   comparisons, such as the gate) and `across` sessions. The gate's floor,
   `benchmarks/baselines/gate-noise-floor-linux-x86_64.csv` (four A/A
   sessions, shared 4-core host), is 1–21 % within a session (median 5 %)
   and 3–114 % across sessions (median 15 %): that gap is why releases are
   compared interleaved. Floors are per machine class, one file per
   platform: `benchmarks/baselines/gate-noise-floor-<system>-<machine>.csv`
   (`linux-x86_64`, `linux-aarch64`, `darwin-arm64`). `scorecard` and
   `bench-gate` load the file for the host that measured the run and refuse
   to score without one (`--noise-floor none` scores against the flat 5 %
   instead). Measure a floor over the suite it will judge:
   `pixi run bench-noise-floor --suite standard -o <file>` for the full
   scorecard. The gate workflow's `noise-floor` mode measures one on a
   GitHub runner.
5. **Give a verdict.** `pixi run bench-compare` reports per case the ratio
   candidate / baseline time (below 1: the candidate is faster) with a 95 %
   bootstrap CI, paired by round when both arms come from one interleaved
   run, and compares it with the case's floor in the matching scope (the
   measured floor × 1.5, never below 5 %; cases the floor runs did not see use
   their domain's 90th percentile):

| Verdict | Rule |
|---|---|
| loss | ratio > 1 + floor and the CI lies above 1 |
| win | ratio < 1 / (1 + floor) and the CI lies below 1 |
| tie | otherwise: inside the noise, or not significant |
| error | the candidate fails a case the baseline runs |

A report gives the geomean ratio and win/tie/loss counts, overall, per
domain and per operation, then the losses, wins and slowest ties. A CI of
`n/a` means the runs recorded no samples (`bench-all` output), so the floor
alone decides: pass one measured from same-build `bench-all` runs
(`bench-compare RUN1 RUN2 --write-noise-floor FILE`) or use `bench-ab`.

```bash
# two releases interleaved, with astropy and fitsio, then the verdicts
pixi run bench-ab --suite standard --peers \
  --subject old=torchfits==1.3.3 --subject new=dist/torchfits-*.whl --run-id rel
pixi run bench-compare rel --base-subject old --cand-subject new \
  --noise-floor benchmarks/baselines/gate-noise-floor-linux-x86_64.csv
pixi run bench-compare rel --peers --cand-subject new   # vs the fastest peer
# two bench-all runs (join runs with + to pool them as min-of-N)
pixi run bench-compare RUN_A RUN_B --noise-floor FLOOR.csv
```

### PR gate

`pixi run bench-gate --candidate <wheel>` runs the `gate` suite (image read
small, large, scaled and MEF; cutouts of a plain and a RICE image; RICE and
GZIP_2 reads and a RICE write; table read small and large, projection, row
window and `where=`; a 300-card header; a `DataLoader` epoch) for the
candidate and a baseline, interleaved, within 240 s of timing. A case that
loses or errors is timed again in a fresh confirmation session (only those
cases, at least 12 rounds), and the gate exits 1 only on a case that loses in
both, so one burst of load on a shared runner cannot fail a PR. The baseline is the latest PyPI release by
default; pass `--baseline torchfits==X.Y.Z`, a wheel, or
`--baseline-results <run>` for a published run (a cross-session comparison:
noisier, unpaired). It writes `gate.md` and `gate_verdicts.csv` next to the
run and appends the report to the GitHub job summary.

`.github/workflows/bench-gate.yml` runs it on `workflow_dispatch` and as a
reusable workflow (optional `baseline`, `harness-ref`, `budget-seconds`;
output `result`: `pass` or `fail`). torchfits builds the Linux x86_64
`cp312-abi3` wheel in one job and hands it over:

```yaml
gate:
  needs: wheel  # uploads the cibuildwheel cp312-manylinux_x86_64 wheel
  uses: astroai/torchfits-harness/.github/workflows/bench-gate.yml@main
  with:
    wheel-artifact: perf-gate-wheel
    baseline: torchfits  # latest PyPI release
```

### Scorecard {#scorecard}

`pixi run scorecard` runs `bench-ab --peers` for the installed torchfits
(or `--candidate <wheel|spec>`), every available comparator and any
`--release torchfits==X.Y.Z`, then writes `<run>/scorecard.md` (and
`--markdown FILE`). The scorecard is published here, under
`docs/assets/bench/<run>/`, and torchfits' `docs/performance.md` links to
it:

- **Summary and per case**: torchfits against the fastest comparator, with
  the ratio, its 95 % CI paired by round, the noise floor used and the
  verdict (rules above; floor: the gate's same-session floors × 1.5, never
  below 5 %);
- **Per comparator**: win / tie / loss and geomean ratio against each of
  astropy, fitsio, CFITSIO direct, fpack, funpack, fitsverify, imcopy;
- **Earlier releases**: the candidate against each release, regressions
  listed;
- **Deficits**: every loss against any comparator, with the measured cause
  and accepted reason from `benchmarks/baselines/deficit_causes.json` (key
  `case_id` or `case_id:comparator`; "cause not measured yet" otherwise);
- arms that did not run (with the reason) and the comparators with no driver.

| Profile | Cases | Budget | Use |
|---|---|---|---|
| `quick` (default) | `gate` suite | 1.5 s per case, CI target ±5 % | proves the pipeline; shared machines |
| `full` | `standard` suite (adds dtypes, writes and the `cli` cases) | 8 s per case, ±2 % | the run to publish, on a quiet host |

```bash
pixi run scorecard                                   # quick
pixi run scorecard --profile full --release torchfits==1.3.3 --release torchfits==1.2.3
pixi run scorecard --run benchmarks_results/<run-id>  # re-render, no timing
pixi run scorecard -- --threads 1                    # extra bench-ab arguments
```

### 1.4.0 release scorecards {#release-scorecards}

`pixi run scorecard --profile full --release torchfits==1.3.3` on five
hosts, 2026-12-06, every one on the 1.4.0rc4 wheels of torchfits aee97b6b
(the 1.4.0 code). The GitHub runners ran the harness `Scorecard` workflow;
the CANFAR sessions ran `scripts/launch_canfar_all_lanes.sh` with lanes
`noise-floor,scorecard`, so each scored against the floor it measured first;
the Mac ran locally. A cell is win/tie/loss against that comparator, with
the geomean ratio in brackets (below 1: torchfits faster). The last column
counts the cases slower than 1.3.3 beyond the floor, with the geomean ratio
against 1.3.3.

| Host | Run | vs fitsio | vs astropy | vs CFITSIO direct | regressions vs 1.3.3 |
|---|---|---|---|---|---|
| GitHub Linux x86_64 (4 CPUs) | [`scorecard_linux_x86_64_20261206_065747`](assets/bench/scorecard_linux_x86_64_20261206_065747/scorecard.md) | 25/0/0 (0.29) | 26/0/0 (0.12) | 22/3/0 (0.46) | 0 of 29 (0.48) |
| GitHub Linux aarch64 (4 CPUs) | [`scorecard_linux_aarch64_20261206_070440`](assets/bench/scorecard_linux_aarch64_20261206_070440/scorecard.md) | 25/0/0 (0.25) | 26/0/0 (0.11) | 23/2/0 (0.37) | 0 of 29 (0.42) |
| macOS arm64 (Apple M2 laptop) | [`scorecard_darwin_arm64_20261206_065722`](assets/bench/scorecard_darwin_arm64_20261206_065722/scorecard.md) | 24/1/0 (0.26) | 25/1/0 (0.13) | 23/2/0 (0.39) | 0 of 29 (0.45) |
| CANFAR session A (Linux x86_64, 8 CPUs) | [`scorecard_linux_x86_64_canfar_a_20261206_065541`](assets/bench/scorecard_linux_x86_64_canfar_a_20261206_065541/scorecard.md) | 23/2/0 (0.27) | 26/0/0 (0.12) | 21/4/0 (0.48) | 4 of 29 (0.54) |
| CANFAR session B (Linux x86_64, 8 CPUs) | [`scorecard_linux_x86_64_canfar_b_20261206_065611`](assets/bench/scorecard_linux_x86_64_canfar_b_20261206_065611/scorecard.md) | 24/1/0 (0.28) | 26/0/0 (0.11) | 24/1/0 (0.44) | 0 of 29 (0.49) |

A CANFAR session holds 8 CPUs (a cgroup quota) of a 192-CPU node it shares
with other sessions, so two sessions are run and a flag counts only when
both raise it.

- **GitHub aarch64.** The first runner given the job was about 3x slower
  than usual: `table_small_projection` took 66.4 µs, against 21.8 µs in
  the published run. It flagged that case against 1.3.3 at 1.07x. The
  published run, on another runner, flags nothing.
- **Session A only, against 1.3.3.** Four cases:
  - `image_large_float32`: 4.3-4.6 ms per round, against 2.6-2.9 ms for 1.3.3.
  - Three small table reads (`table_small_read`, `table_large_rows`,
    `table_small_projection`): 1.23-1.41x.

  Session A's node was slower for every library. fitsio read the 1k-row
  table in 0.55 ms there, against 0.29 ms in session B, and the 16 MB image
  in 5.2-6.1 ms, against 4.7 ms. torchfits stays ahead of fitsio on all
  four cases in both sessions. Session B, run in the same hour, flags
  nothing: it reads the image in 2.63-2.66 ms, against 2.71-2.76 ms for
  1.3.3. In session A, every arm that reads into freshly allocated memory
  slowed, and 1.3.3 did not. This is the node-dependent slow mode of
  [astroai/torchfits#295](https://github.com/astroai/torchfits/issues/295).
- **The CANFAR table slow mode.** It did not appear in these two sessions:
  - `table_large_read`: 1.23 and 1.31 ms, against 1.73 and 2.64 ms for 1.3.3;
  - `table_large_where`: level with 1.3.3.

  In two sessions of the same week, on the 1.4.0rc4 wheels of 99a93a59
  ([A](assets/bench/scorecard_linux_x86_64_canfar_a_20261206_030351/scorecard.md),
  [B](assets/bench/scorecard_linux_x86_64_canfar_b_20261206_030421/scorecard.md)),
  both sessions flagged the two reads at 2.57-2.60 ms and 1.59-1.89 ms.
  Their table code is the same as this release's. Per round, a 1.4.0
  worker reads that table either in 1.1-1.5 ms or in 2.2-3.3 ms, with the
  same 129 page faults per call. fitsio takes 30-41 ms, and CFITSIO direct
  4.3-7.7 ms.

### 1.4.1rc1 scorecards {#release-scorecards-141}

`pixi run scorecard --profile full --release torchfits==1.4.0` in four CANFAR
sessions (8 CPUs each, on shared Xeon Platinum 8568Y+ nodes), 2026-12-13,
through `scripts/canfar_all_lanes_incontainer.sh` with lanes
`noise-floor,scorecard,probe-where`, so each session scored against the
floor it measured first. Sessions A and B ran torchfits `0904a90a`, 1.4.1rc1
before its last commits: CFITSIO error- and write-path fixes, `read_hdus`
resolving `mmap` like `read`, and read-ahead windows for Lustre, CephFS and
NFS. Sessions C and D ran `11f36bdc`, the 1.4.1rc1 release head. The
fixtures live on the session's `/scratch`, a node-local ext4 volume, where
the windows do not engage. The 1.4.0 arm is the 1.4.0 wheel, built from its
tag in the same session. Cells read as in the
[1.4.0 table](#release-scorecards).

| Session | Run | vs fitsio | vs astropy | vs CFITSIO direct | regressions vs 1.4.0 |
|---|---|---|---|---|---|
| A | [`scorecard_linux_x86_64_bench_rc1c-bench-a_20261213_043002`](assets/bench/scorecard_linux_x86_64_bench_rc1c-bench-a_20261213_043002/scorecard.md) | 23/2/0 (0.26) | 26/0/0 (0.11) | 19/6/0 (0.42) | 3 of 30 (1.01) |
| B | [`scorecard_linux_x86_64_bench_rc1c-bench-b_20261213_050021`](assets/bench/scorecard_linux_x86_64_bench_rc1c-bench-b_20261213_050021/scorecard.md) | 24/1/0 (0.27) | 26/0/0 (0.11) | 20/4/1 (0.55) | 8 of 30 (1.09) |
| C | [`scorecard_linux_x86_64_bench_rc1h-bench-a_20261213_071023`](assets/bench/scorecard_linux_x86_64_bench_rc1h-bench-a_20261213_071023/scorecard.md) | 22/3/0 (0.24) | 26/0/0 (0.10) | 21/4/0 (0.37) | 1 of 30 (0.98) |
| D | [`scorecard_linux_x86_64_bench_rc1h-bench-b_20261213_071027`](assets/bench/scorecard_linux_x86_64_bench_rc1h-bench-b_20261213_071027/scorecard.md) | 22/3/0 (0.23) | 26/0/0 (0.10) | 23/2/0 (0.37) | 0 of 30 (1.00) |

**No case is slower than 1.4.0 in more than one session.** The flags do not
overlap:

- A: `compressed_gzip2_int32`, `image_cube_float32`, `image_medium_uint8`.
- B: `compressed_hcompress_int16`, `cutout_large_64`, `image_mef_ext5`,
  `loader_epoch_64`, `table_large_projection`, `table_large_read`,
  `table_large_where`, `table_small_projection`.
- C: `table_large_rows` (1.11x).
- D: none.

- **Both installs run at one of two speeds per process.** Each case's
  slowest time over its fastest, across the four sessions, has a median of
  1.33 for the candidate and 1.31 for 1.4.0 (the 25 in-process cases). A
  session flags a case when the two processes land in different modes: the
  per-process two-speed behaviour of
  [astroai/torchfits#295](https://github.com/astroai/torchfits/issues/295).
  Either install can get the fast mode:
  - `cutout_large_64`: the candidate took 99, 100, 96 and 93 µs in A to D;
    1.4.0 took 99, 71, 97 and 80 µs;
  - `table_small_read`: the candidate took 90, 85, 85 and 67 µs; 1.4.0
    took 83, 81, 82 and 83 µs.
- **`table_large_read`** sat in the candidate's slow band in A and B: 2.2
  and 3.0 ms, against 1.8 and 1.4 ms for 1.4.0. In C and D it is level:
  1.63 and 1.54 ms, against 1.77 and 1.45 ms. Measured locally instead (4 idle
  CPUs, 15 rounds of interleaved processes), 1.4.1rc1 at `11f36bdc` reads it
  at 1.00x the time of the 1.4.0 wheel. The same check gives these ratios:
  - `table_small_read`: 1.02x. That is about 1 µs per call: nine more Python
    calls per read, from the path-classification fixes. The system calls are
    the same.
  - `image_write_float32`: 0.98x.
  - `compressed_write_gzip2_int16`: 0.94x.
- **`where=` scan (`probe-where`).** The splits are `where MAG > 25` (a
  float32 column) with and without mmap, the one-column read it filters,
  and the A/B-style batches, with 1 and with the default pool size:
  - A and B: no split is slower than 1.4.0 in both. Most ratios fall between
    0.97 and 1.03. The largest, 1.26 and 1.33 for the one-thread
    `where_mmap_reg` splits in A, are 1.00 in B;
  - C and D: one split is slower than 1.4.0 in both, `where_mmap_reg` with
    the default pool (1.25 and 1.13). It is the same call as `where_mmap`,
    timed again after the harness imports its A/B case registry. The call
    timed just before the import, `where_mmap`, is level in C and D (0.96
    and 1.02), and the scan's float comparison is unchanged since 1.4.0. The
    split's repeats fall in the same two bands for both installs, and in B
    the same split went the other way (0.77);
  - the page faults per call are the same: 129 with mmap, 0 without.
- **`image_write_float32` against CFITSIO direct** is a loss in B (1.13x)
  and a tie in A, C and D. One of the four 1.4.0 CANFAR sessions also scored
  it a loss (1.35x). The write goes to the session's `/scratch`.

### Disk to GPU

True **disk→GPU** (GPUDirect Storage / cuFile, or a CFITSIO path that never
touches host RAM) is **not** implemented. Every Python FITS stack here
decodes on the host, then copies with `.to(device)`. Exploring a direct path
is a **2.0** item (see the [torchfits roadmap](https://github.com/astroai/torchfits/blob/main/docs/roadmap.md)) — not a 1.x claim.

### Tables on GPU transports

Table GPU transport rows compare `table.read_torch(..., device=cpu)` against
`device=cuda` / `device=mps` on a medium mixed catalog case
(`mixed_100000`). Decode still happens on the host; the GPU column measures
host decode plus H2D copy into tensor columns.

## Remote lane {#remote-lane}

The remote lane times remote and cached reads:
torchfits against the workflows people use instead (astropy + fsspec,
`aws s3 cp` / `s5cmd` / `rclone` staging, `cp` / `rsync` to node-local disk,
fitsio on a staged copy), from each source, cold and warm. It runs locally
against servers it starts itself, so it needs no network and runs in CI, and
the same cases run against real endpoints on CANFAR and HPC clusters.

```bash
pixi run -e remote subject /path/to/torchfits-*.whl  # the remote env has its own subject
pixi run bench-remote                     # ci tier, wan profile, every case
pixi run bench-remote --faults            # + the fault matrix
pixi run bench-remote --profile lan --filter '^http_'
pixi run bench-remote --subject base=torchfits==1.3.3 --subject cand=dist/torchfits-*.whl
pixi run bench-remote --list              # cases, arms, comparator versions
pixi run remote-servers                   # just the servers, with export lines
pixi run remote-test                      # server tests + the fault invariant
```

`bench-remote` builds the dataset tier, starts the stack, runs the `remote`
suite through `bench-ab` (interleaved rounds, adaptive CIs, the rules of
[Noise, confidence intervals and verdicts](#noise-confidence-intervals-and-verdicts)),
calls `bench-compare --peers` (torchfits against the fastest alternative per
case) and writes `benchmarks_results/<run-id>/remote.md` with the verdicts,
a per-arm table and the comparator versions. `results.csv`,
`samples.csv.gz` and `verdicts.csv` are the usual bench-ab files;
`metrics.csv` holds the per-call metrics below.

### Local stack

All under `benchmarks/remote/`: `httpserver.py` (HTTP/1.1 with Range,
conditional requests, keep-alive, and per-path request and byte counters at
`GET /__ctl/stats`), `proxy.py` (a throttling TCP proxy in front of MinIO,
with byte and connection counters), `minio.py` (conda-forge `minio-server`
with throwaway keys: a test server, never a torchfits dependency) and
`datasets.py` (`ci` tier, ~57 MB: a 2048² float32 image, a RICE 4096² int16
image, an 8-extension MEF, a 400k-row table, 128 stamps; `full` tier up to
16384² and 10M rows).

Network profiles (`--profile`): `lan` (0.5 ms, uncapped), `wan` (20 ms per
request, 100 MB/s shared, the default), `slow` (60 ms, 20 MB/s), or
`latency_ms=..,bandwidth_mbps=..`. Faults (`httpserver --fault`, or `POST
/__ctl/faults`): `status` (5xx/429 with optional `Retry-After`), `truncate`
(close after N body bytes while `Content-Length` promises more), `reset`
(TCP RST after N bytes), `stall`, `ignore_range` (200 with the whole file);
each matches a path regex, range or full requests, and fires N times.

### Cases and metrics

Cold arms empty every cache before each timed call (an untimed hook); warm
arms fill it once. Each call also records, untimed, network bytes, requests
(HTTP) or connections (S3), objects fetched, payload and item count, from
which the report derives MB/s, items/s and the cache hit rate. Time to first
byte is the `first_byte` case; time to first batch is `first_batch` (16 of
128 remote files through a `DataLoader`). `pixi run bench-remote --list`
prints every case (HTTP, S3, VOSpace, filesystem staging; cold and warm).

The `vos_*` cases run only where `TFH_REMOTE_VOS` names a VOSpace container
(CANFAR); `fs_*` stage `TFH_REMOTE_DATA` into the worker's `TMPDIR` (set it to
`$SLURM_TMPDIR` or `/scratch`). GPU idle fraction is the ML lane's
metric, not measured here.

The `pub_*` cases run only with `TFH_REMOTE_PUBLIC=1`. They read two public
files from STScI's open-data bucket on AWS (us-east-1) with no credentials: an
HST ACS drizzled image (224 MB, `stpubdata/hst/public/j8pu/...`) and a
Pan-STARRS1 RICE-compressed stack (68 MB,
`stpubdata/panstarrs/ps1/public/rings.v3.skycell/...`). Every arm reads
anonymously: torchfits with `AWS_SKIP_SIGNATURE`, s3fs with `anon=True`,
obstore with `skip_signature`, aws and s5cmd with `--no-sign-request`. They
show torchfits on an archive the team does not run, across a real WAN. No
proxy sits on that path, so they record time and payload but not network bytes
or requests.

### The torchfits arm

Every case calls torchfits through `benchmarks/remote/tf_adapter.py`, so a
new API is a change there, not in the cases. It feature-detects the
installed subject and skips an arm, with the reason, when the API is absent:

| Adapter call | torchfits 1.3.x | torchfits 1.4.0 |
|---|---|---|
| `fetch`, `fetch_many` | `data.resolve_local_path`, `data.remote.prefetch_urls` into a per-arm `cache_dir` | `torchfits.stage(sources, to=..., workers=...)` |
| `stage_dir` | SKIPPED | `torchfits.stage(directory, to=...)` |
| `read`, `read_header`, `read_subset`, `table.read_torch` on a URL | CFITSIO's network driver; `read_subset` uses HTTP Range for uncompressed 2-D images only | the same calls with partial remote reads (`torchfits._io_engine.remote_partial`) |
| `s3://` URLs | SKIPPED | object-store source, detected when `torchfits.data.remote.is_remote_url("s3://…")` is true; endpoint and keys come from the standard `AWS_*` variables the stack exports |
| cache counters | `cache.get_cache_stats()` (in-process only) | numeric keys are copied into `metrics.csv` as `tf_*` |

The SSRF guard refuses loopback URLs; the adapter lets `127.0.0.1` through
in the benchmark process only. `TFH_TORCHFITS_S3=0` forces the S3 arms off.

### Comparators

| Arm | Workflow |
|---|---|
| `astropy_fsspec` / `astropy_fsspec_s3` | `fits.open(url, use_fsspec=True, lazy_load_hdus=True)`, `.section` for cutouts |
| `fsspec` / `s3fs` | raw reads: `get_file`, one concurrent `get` for many files, `cat_file(0, 2880)` for a header |
| `obstore` | the Rust `object_store` bindings: streamed `get`, 16 threads for many objects |
| `s5cmd`, `awscli`, `rclone` | `s5cmd cp`, `aws s3 cp [--recursive]`, `rclone copyto`/`copy`/`copyurl` |
| `fitsio_staged`, `astropy_staged` | stage with fsspec/s3fs (or `s5cmd` in `s3_loader_epoch_cold`), then read the local copy |
| `cp`, `rsync`, `shutil` | `cp -r`, `rsync -a --whole-file`, `shutil.copytree` for `fs_*` |
| `vcp`, `vos_client` | VOSpace CLI and Python client; not on conda-forge, installed on CANFAR only |

An arm whose tool is missing is SKIPPED with what to install; nothing is
dropped silently.

### Fault matrix

`bench-remote --faults` arms each scenario of `benchmarks/remote/faults.py`
on an unthrottled server, runs a torchfits `fetch` (into the cache) and a
`read` (to a tensor), then repeats it as a user would. The contract: transient
faults (one 503, one 429, a truncated body, a reset, a stall past the
timeout, a resume the server answers with 200) are retried without the user;
permanent ones (500 every time) surface as a typed error, and never a
corrupt or partial cache entry. `pixi run remote-test` asserts the
invariant (exact data or an exception, no corrupt final cache entry); the
report records which scenarios already meet the retry half.

### torchfits 1.4.0

Both runs measured the 1.4.0rc4 wheels of torchfits aee97b6b (the 1.4.0
code) on 2026-12-06, against the fastest alternative per case; flat 5 %
floor.

**Simulated WAN**
([`remote_ci_wan_linux_x86_64_20261206_065748`](assets/bench/remote_ci_wan_linux_x86_64_20261206_065748/remote.md);
GitHub x86_64 runner, `ci` tier, `wan` profile): 25 cases, **18 wins,
6 ties, 1 loss**, geomean 0.70.

- Partial reads: a cutout takes 0.28-0.37x of the best alternative, cold
  or warm, over HTTP or S3. A 1k-row window of a remote table takes 0.24x
  of fitsio on a staged copy, and two columns read warm 0.30x of astropy on
  a staged copy. The first `DataLoader` batch arrives in 0.43x of the time.
- Whole files tie with the best downloader (fsspec, obstore).
- The loss is `fs_stage_small_files`: staging 128 small files from a local
  directory takes 54.3 ms against 7.9 ms for `cp -r`, per-file cache
  bookkeeping that larger files amortise (`fs_stage_large_files`: 0.58x of
  `shutil`).
- The fault matrix meets the contract in every scenario. Each transient
  fault is retried without the user, `500 always` raises a typed error, and
  no fault leaves a corrupt cache entry.

**CANFAR**
([`remote_canfar_20261206_065641`](assets/bench/remote_canfar_20261206_065641/remote.md);
STScI's public S3 bucket in us-east-1, CANFAR VOSpace, `/arc` to
`/scratch`): 9 cases, 5 wins, 2 ties, 2 losses, geomean 0.72.

- A cold read of a 75 MB HDU of a 224 MB HST file takes 1.83 s, against
  3.41 s to download the file and read it with fitsio.
- Cutouts take 0.12-0.40x of astropy with fsspec.
- A large VOSpace fetch ties with the `vos` client.
- The losses:
  - `fs_stage_small_files`: 3.21x of `shutil`
    ([astroai/torchfits#297](https://github.com/astroai/torchfits/issues/297)).
  - `vos_small_files_cold`: 32 small files from VOSpace, 4.2 s against
    3.3 s for the `vos` client. The interval is wide (1.17-2.00), and the
    case was a 1.27x tie in the earlier run. torchfits negotiates one
    transfer per file
    ([astroai/torchfits#299](https://github.com/astroai/torchfits/issues/299)).

### Before 1.4: torchfits 1.3.3 (`remote_ci_wan_20261129_062146`)

This run predates the 1.4 remote work; it is the baseline that work started
from. Subject: a torchfits wheel built at 4b38939 (version string 1.3.3), `ci`
tier, `wan` profile (20 ms, 100 MB/s), one shared 4-core Linux x86_64 host;
noise floor flat 5 % (no remote floor measured yet; every loss has a CI
well clear of it). Files:
[`docs/assets/bench/remote_ci_wan_20261129_062146/`](assets/bench/remote_ci_wan_20261129_062146/remote.md)
(`remote.md` has the per-case verdicts, the per-arm table and the fault
matrix). Torchfits against the fastest alternative per case: **2 wins,
14 losses, 11 skipped** (geomean 2.57×).

What the counters showed on 1.3.3 (per call, from `metrics.csv`):

- `torchfits.read(url)` opened the URL through CFITSIO's network driver five
  times and fetched the whole file each time: 40 requests and 168.5 MB on the
  wire for a 16.8 MB image; `read_header` moved 16.8 MB where astropy +
  fsspec reads 5.2 MB.
- The uncompressed cutout, the one partial read 1.3.3 had (2 Range requests,
  2.1 MB), beat every alternative by 2.7×.
- Many files were fetched one at a time: 128 small files in 663 ms versus
  147 ms for one concurrent fsspec batch.
- No fault left a corrupt or partial cache entry, and permanent faults
  raised; no transient fault was retried.

### Real endpoints (CANFAR, HPC)

`bench-remote --external` starts no servers: cases read `TFH_REMOTE_HTTP`
(an HTTPS base URL holding the tier), `TFH_REMOTE_S3_BUCKET` with optional
`TFH_REMOTE_S3_ENDPOINT` and `TFH_REMOTE_S3_PREFIX` (keys from the standard
AWS chain), `TFH_REMOTE_VOS` (a `vos:` container) and the tier directory
(`--data-dir`, for the manifest and the `fs_*` staging source). Unset
sources are SKIPPED by name; network bytes are not counted. Recipes (stubs:
not run by CI, and they launch nothing):

| Script | Where | What |
|---|---|---|
| `scripts/remote_lane_upload.sh [ci\|full]` | anywhere with credentials | build the tier and copy it to `TFH_UPLOAD_S3` (e.g. CANFAR/Arbutus object storage), `TFH_UPLOAD_VOS`, `TFH_UPLOAD_FS` (`$PROJECT`, `/arc/projects/...`) |
| `scripts/canfar_remote_lane.sh` | inside a CANFAR session | object storage, VOSpace (`vcp`, `vos`) and `/arc` → `/scratch` staging; worker scratch on `/scratch` |
| `scripts/hpc_remote_lane.sbatch` | `sbatch` on a SLURM cluster | `$PROJECT` → `$SLURM_TMPDIR` staging (`fs_*`) and the site's S3 endpoint (`s3_*`); worker scratch on `$SLURM_TMPDIR` |

## Cold start

`benchmarks/bench_import_boundary.py` times each public entry point in a
fresh interpreter, from spawn to exit, and records whether PyTorch was
loaded. It writes its own FITS files with the standard library, so it runs
in a torch-free environment. `--strict` gates on the torch boundary and on
the per-entry-point budgets in the script:

```bash
pixi run python benchmarks/bench_import_boundary.py           # report
pixi run python benchmarks/bench_import_boundary.py --strict  # boundary + timing gate
```

## Correctness checks

| Check | Command | Validates |
|---|---|---|
| fitsio parity | `pixi run pytest tests/test_fitsio_upstream_smoke.py -q` | Common fitsio image, header, table, compression, and checksum workflows |
| Astropy parity | `pixi run pytest tests/test_astropy_upstream_smoke.py -q` | Common Astropy HDU, header, image, compressed-image, table, and scaled-data workflows |
| Subject import | `pixi run test` | Every module under `tests/` collects against the installed wheel, the public-surface registry matches it, and the fitsio/astropy upstream smokes pass |
| Whole harness | `pixi run test-all` | Every test under `tests/`; corpus cases skip until `pixi run corpus-fetch` |
| Bit-exact corpus parity | `pixi run corpus-fetch && pixi run corpus-test` | Every image and table column of the real and synthetic corpus bit-identical to CFITSIO direct, fitsio and astropy ([parity](parity.md#bit-exact-read-parity-on-the-corpus)) |
| Written files | `pixi run test`, `pixi run verify-writes` | Every torchfits-written fixture passes fitsverify with zero errors and reads back in astropy, fitsio and CFITSIO direct; `verify --strict` gives fitsverify's verdict |

## Reproducing

```bash
pixi run bench-fits
pixi run bench-fitstable
pixi run bench-all
# Full transport matrix (mmap on + off; GPU rows when CUDA or MPS is present):
pixi run python benchmarks/bench_all.py --profile lab --scope all --mmap-matrix
pixi run python benchmarks/bench_all.py --scope fits --filter '^(scaled_|compressed_|mef_)'
```

Named suites live in `benchmarks/suites.py` and resolve to `bench_all.py`
flags (`--scope` / `--filter` / `--operation` / GPU / mmap / profile); the
`release` suite is the full fits + fitstable matrix with mmap on and off, and
GPU when present:

```bash
pixi run bench-suite hcompress
pixi run bench-suite compressed_rice -- --no-mmap
pixi run bench-deficit-focus              # hcompress + tiny_int8 + narrow predicates
pixi run bench-deficit-focus predicate
```

Rankings and comparisons group by `(domain, case_id, family, mmap_target)` so
mmap-on and mmap-off peers are never cross-compared. CANFAR sessions clone
this repository and install a torchfits wheel (`TORCHFITS_WHEEL`, a URL or
path; PyPI otherwise); they do not compile torchfits. Check the launcher
first with `bash scripts/selfcheck_canfar_launcher.sh`.

| Task | Host | Run ID prefix |
|---|---|---|
| `pixi run bench-exhaustive-local` | Mac CPU + MPS | `exhaustive_mps_*` |
| `TORCHFITS_BENCH_MODE=exhaustive-cpu bash scripts/launch_canfar_gpu_bench.sh` | CANFAR multicore CPU | `exhaustive_cpu_*` |
| `bash scripts/launch_canfar_gpu_bench.sh` | CANFAR CUDA (`@staging`, x509 auth) | `exhaustive_cuda_*` |
| `bash scripts/fetch_canfar_bench_vos.sh <run>` then `bash scripts/patch_canfar_exhaustive_docs.sh <run> <torchfits version>` | any | fetches a CANFAR run and patches the [multi-host tables](#multi-host-exhaustive-runs) |
| `TORCHFITS_VERSION=<v> pixi run bench-release-scorecard -- <run_dir>...` | any | patches the [multi-host tables](#multi-host-exhaustive-runs) |
| `pixi run bench-cfitsio-direct` | local C | full-suite pure vendored CFITSIO (`--profile full`) |

**CFHT MegaCam cutouts.** `pixi run bench-megacam` times repeated cutouts of
public CFHT MegaCam Rice `.fz` MEFs: `torchfits_cached` / `fitsio_cached`
(open once, N× subset; the ranked pair), `torchfits_materialize` (decompress
the plane once, then slice) and `torchfits_naive` (re-open per cutout; not
ranked). Throughput is cutout payload MB/s, from `ZNAXIS*`. The sample is
fetched by torchfits (`scripts/fetch_cfht_megacam_sample.sh`):

```bash
pixi run bench-megacam -- --data-dir /path/to/torchfits/benchmarks_data/cfht_megacam
```

## Benchmark scripts

| Entry point | Script | What |
|---|---|---|
| `pixi run bench-fits` / `bench-fitstable` / `bench-all` / `bench-mps` | `bench_all.py` | The exhaustive matrix: runs `bench_fits_io.py`, `bench_fitstable_io.py`, `bench_fits_write.py` (write→compress) and `bench_gpu_transports.py` |
| `pixi run bench-ab`, `bench-compare`, `bench-noise-floor`, `bench-gate`, `scorecard` | `bench_ab.py`, `scripts/bench_*.py`, `scripts/scorecard.py` | Interleaved runs, verdicts, noise floors, the PR gate and the scorecard ([Methodology](#methodology)) |
| `pixi run comparators`, `cookbook` | `comparators.py`, `cookbook.py` | Comparator inventory; lines and time per task ([cookbook](cookbook.md)) |
| `pixi run bench-corpus` | `bench_corpus.py` | Real archive files read by torchfits, astropy and fitsio |
| `pixi run bench-remote` | `remote/run.py` | [Remote lane](#remote-lane) |
| `pixi run bench-cpp` | `bench_cpp_backend.py` | Bounded C++ backend comparison |
| `pixi run bench-cfitsio-direct` | `run_cfitsio_direct_bench.py` | Pure-C CFITSIO microbench (needs a vendored tree) |
| `pixi run bench-ml`, `bench-megacam`, `bench-median-stack`, `bench-metadata` | `bench_ml_loader.py`, `bench_megacam_cutouts.py`, `bench_median_stack.py`, `bench_metadata.py` | DataLoader throughput, MegaCam cutouts, MEF median stack, metadata calls |
| `pixi run api-overhead` | `scripts/api_overhead.py` | Per-call Python cost over the bindings |
| CANFAR `bench-cpu`, `bench-megacam`, `bench-gpu` lanes | `bench_arrow_tables.py`, `bench_http_stream.py`, `bench_science_pipeline.py`, `bench_gpu_memory.py`, `bench_denoise.py` | Arrow tables, HTTP cutouts, a coadd + cutout pipeline, GPU memory, the dark→blank denoiser |
| `pixi run python benchmarks/<script>` | `bench_import_boundary.py`, `bench_table.py` | [Cold start](#cold-start); `TableHDU` API timing |

## Multi-host exhaustive runs

The tables in this section are generated by `scripts/patch_bench_docs.py`
from the 2026-12-06 `bench-all --profile lab --mmap-matrix` runs of the
1.4.0rc4 wheels of torchfits aee97b6b (the 1.4.0 code). There are three runs:
- CPU, in a CANFAR session (8 CPUs of a 192-CPU node);
- CUDA, in a CANFAR GPU session (`TORCHFITS_BENCH_MODE=pack`);
- CPU and MPS, on an Apple M2 laptop.

Only these runs have GPU cells: `.github/workflows/bench-report.yml`
(`workflow_dispatch`) is CPU-only.

Each run's `summary.md`, `results.csv` (every measured configuration),
`fitstable_results.csv`, `fits_write_results.csv` and
`torchfits_deficits.csv` are published under `docs/assets/bench/<run>/`:
CPU [summary](assets/bench/exhaustive_cpu_20261206_095226/summary.md),
[results.csv](assets/bench/exhaustive_cpu_20261206_095226/results.csv);
CUDA [summary](assets/bench/exhaustive_cuda_20261206_065511/summary.md),
[results.csv](assets/bench/exhaustive_cuda_20261206_065511/results.csv);
MPS [summary](assets/bench/exhaustive_mps_20261206_065722/summary.md),
[results.csv](assets/bench/exhaustive_mps_20261206_065722/results.csv).

**Deficits against fitsio.** Each torchfits row is compared with the best
fitsio or astropy method for the same case and destination.
- **Mac run (CPU and MPS):** none beyond the run's noise.
  - All 94 rows that trail lie inside their intervals.
  - All take under 1.2 ms.
- **CANFAR CPU run:** three table cases.
  - `narrow_100000` read_full: 1.55x (1.48 against 0.96 ms) on the default
    path. The specialized path, timed in another worker process of the
    same run, reads the table in 0.78 ms. This is the CANFAR table slow
    mode of the [release scorecards](#release-scorecards). Across the rc4
    runs this read took 0.85-1.66 ms, against fitsio's 0.64-1.11 ms. On the
    Mac it takes 0.22 ms, against 0.57 ms
    ([astroai/torchfits#295](https://github.com/astroai/torchfits/issues/295)).
  - The 10k-row ASCII table's predicate filters: 1.05-1.06x (0.39 against
    0.37 ms).
- **CUDA run:** no CUDA cell trails fitsio beyond noise. Two 2-D int16
  reads are at 1.00-1.01x. Its host-side rows show two deficits:
  - `narrow_100000` read_full: 1.86x (1.54 against 0.83 ms). This is the
    CANFAR table slow mode again.
  - A 1k-row variable-length table's predicate filter, on the specialized
    path: 1.15x (0.31 against 0.27 ms). The default path filters it in
    0.17 ms, against 0.22 ms for fitsio. In the other CANFAR runs, the
    specialized path took 0.19-0.24 ms, against fitsio's 0.22-0.28 ms.

**DataLoader workers.** The GPU pack's `bench_ml_loader` uses a plain
`Dataset` whose `__getitem__` calls `torchfits.read()`. It reads 200 frames
of 2048x2048 float32, in batches of 16, with 8 workers in the 8-CPU
session.

On the 1.4.0rc4 wheels of 99a93a59, torchfits read at 0.87x of fitsio's
throughput for uncompressed frames and at 0.58x for RICE frames. In every
worker it ran a native pool as large as the session's CPUs: 64 threads in
an 8-CPU quota. aee97b6b caps the pool of a DataLoader worker at its share
of the CPUs, on any read. On it, the same benchmark reads at 1.01x and
1.35x of fitsio.

On GitHub's 4-CPU runners, with 4 workers and 96 frames, the comparison is:

| frames | torchfits 1.3.3 | 99a93a59, uncapped | aee97b6b, capped |
|---|---|---|---|
| uncompressed | 0.94-1.08x | 1.03-1.07x | 1.01-1.13x |
| RICE | 0.95-1.03x | 1.48-1.54x | 1.34-1.42x |

All figures are throughput against fitsio. On a VM with dedicated CPUs,
an uncapped pool can use the CPUs that other workers leave idle, so the
cap gives back part of the RICE lead there. torchfits still reads at
1.34x of fitsio or better.

**GPU integer dtypes.** The CUDA deficit rows compare
`torchfits.read(..., scale_on_device=True)` with
`torch.from_numpy(fitsio.read(...)).to(cuda)`, which is not dtype-equivalent
for scaled integer files: torchfits copies the narrow storage type and applies
`BZERO` on the device (generic `BSCALE`/`BZERO` gives `float32` on device),
while fitsio copies its native or unsigned array. For like-for-like integer
timing the suite also records `torchfits_dtype_fair_device`
(`read_tensor(..., raw_scale=True)`).

## I/O transport and backend

Tensor `disk→CPU→GPU` (mmap off) and `disk→RAM→GPU` (mmap on) rows appear
only when the CSV was produced on CUDA or MPS, so the CPU run below leaves
them empty. `disk→GPU` is always empty: every backend decodes on the host
([Disk to GPU](#disk-to-gpu)). Table GPU transports are not in the generated
tables.

<!-- BENCH_IOPATH_BEGIN -->
_Measured torchfits 1.4.0rc4; run `exhaustive_cpu_20261206_095226`._

Source: `docs/assets/bench/exhaustive_cpu_20261206_095226/results.csv` (mmap on+off matrix.)
Cell values are median wall-clock over all comparable OK rows in the
`(domain × I/O transport × backend)` bucket; throughput is intentionally
omitted because the cell aggregates heterogeneous payloads and would
produce physically-impossible rates when small and large sizes are
median-mixed. See `scripts/render_bench_iopath_table.py` for the
aggregation rules.

### Tensor I/O (IMAGE HDU) (fits)

| I/O transport | `torchfits` (libcfitsio) | `astropy` | `fitsio` | `cfitsio` (direct) |
|---|---:|---:|---:|---:|
| `disk→CPU` | `0.11 ms` (n=174) | `0.71 ms` (n=253) | `0.23 ms` (n=261) | — (engine exposed under `torchfits`) |
| `disk→RAM→CPU` | `0.12 ms` (n=174) | `0.65 ms` (n=184) | — (rows skipped under `strict_mmap_fairness`) | — (engine exposed under `torchfits`) |
| `disk→GPU` | — | — | — | — |
| `disk→CPU→GPU` | — | — | — | — |
| `disk→RAM→GPU` | — | — | — | — |

### Table I/O (fitstable)

| I/O transport | `torchfits` (libcfitsio) | `astropy` | `fitsio` | `cfitsio` (direct) |
|---|---:|---:|---:|---:|
| `disk→CPU` | `0.28 ms` (n=216) | `3.34 ms` (n=184) | `0.79 ms` (n=216) | — (engine exposed under `torchfits`) |
| `disk→RAM→CPU` | `0.24 ms` (n=216) | `3.25 ms` (n=184) | — (rows skipped under `strict_mmap_fairness`) | — (engine exposed under `torchfits`) |
| `disk→GPU` | — | — | — | — |
| `disk→CPU→GPU` | — | — | — | — |
| `disk→RAM→GPU` | — | — | — | — |
<!-- BENCH_IOPATH_END -->

Rows are I/O transports, columns backends; treat a cell as a coarse
representative number, not a precise benchmark. The pure-C CFITSIO column is
`pixi run bench-cfitsio-direct`
(`benchmarks/cfitsio_direct/bench_cfitsio_direct.c`), run separately.

## Performance highlights

<!-- BENCH_HIGHLIGHTS_BEGIN -->
_Measured torchfits 1.4.0rc4; run `exhaustive_cpu_20261206_095226`._

The following table showcases median wall-clock times for key FITS tensor and table cases. The **specialized** column is `torchfits_specialized` (open-once / subset-reader paths); it is empty when that path was not measured.

| Benchmark Case | Device | torchfits | torchfits (specialized) | astropy (via torch) | fitsio (via torch) | Win vs Astropy | Win vs fitsio |
|---|---|---:|---:|---:|---:|---:|---:|
| Large tensor read (Float32 2D, 16.0 MB) | CPU | **2.57 ms** | 2.56 ms | 12.52 ms | — | **4.88x** | **—** |
| Compressed tensor read (Rice, 1.1 MB) | CPU | **3.42 ms** | 3.17 ms | 33.07 ms | 12.68 ms | **10.42x** | **4.00x** |
| Repeated cutouts (50x 100x100) | CPU | **696.1 μs** | 720.4 μs | 89.18 ms | 5.18 ms | **128.12x** | **7.44x** |
| Table read (100k rows, 8 cols, mixed) | CPU | **1.41 ms** | 1.28 ms | 48.92 ms | — | **38.10x** | **—** |
| Varlen table read (100k rows, 3 cols) | CPU | **82.22 ms** | 81.47 ms | 924.59 ms | — | **11.35x** | **—** |
<!-- BENCH_HIGHLIGHTS_END -->

## Performance comparisons & edge cases {#performance-deficits}

<!-- BENCH_DEFICITS_BEGIN -->
_Measured torchfits 1.4.0rc4; run `exhaustive_cpu_20261206_095226`, `exhaustive_cuda_20261206_065511`, `exhaustive_mps_20261206_065722`._

Cases where torchfits is **not** first in its comparison family (CPU and GPU), at most 4 per platform, largest lag first. GPU lags may reflect software or hardware limits — they are listed, not hidden. **Method** is the torchfits arm (`torchfits`: the default API; `_specialized`: the open-once / subset-reader path; `_device`: a GPU destination); each is ranked in its own family.

| Platform | Domain | Case | Method | mmap | torchfits | Peak RSS (MB) | Winner | Lag |
|---|---|---|---|---|---:|---:|---|---:|
| Linux x86_64 / CPU | table | narrow_100000 [read_full] | `torchfits` | off | 1.48 ms | 394.9 | fitsio/fitsio_torch | 1.55× |
| Linux x86_64 / CPU | table | ascii_10000 [predicate_filter_selective] | `torchfits_specialized` | off | 389.3 μs | 501.4 | fitsio/fitsio | 1.06× |
| Linux x86_64 / CPU | table | ascii_10000 [predicate_filter] | `torchfits_specialized` | off | 385.6 μs | 501.4 | fitsio/fitsio | 1.05× |
| Linux x86_64 / CPU | table | ascii_10000 [predicate_filter] | `torchfits` | off | 380.9 μs | 501.4 | fitsio/fitsio_torch | 1.02× |
| Linux x86_64 / CUDA | tensor | medium_int16_2d [read_full @ cuda] | `torchfits_device` | off | 714.7 μs | 910.8 | fitsio/fitsio_torch_device | 1.01× |
| Linux x86_64 / CUDA | tensor | small_int16_2d [read_full @ cuda] | `torchfits_specialized_device` | off | 132.6 μs | 916.5 | fitsio/fitsio_torch_device_specialized | 1.00× |
| macOS arm64 / CPU | table | narrow_100000 [read_full] | `torchfits` | off | 1.53 ms | 870.0 | fitsio/fitsio_torch | 1.86× |
| macOS arm64 / CPU | tensor | tiny_int64_3d [read_full] | `torchfits` | off | 186.2 μs | 892.6 | fitsio/fitsio_torch | 1.56× |
| macOS arm64 / CPU | tensor | tiny_int32_2d [read_full] | `torchfits_specialized` | off | 77.7 μs | 892.6 | fitsio/fitsio_torch | 1.42× |
| macOS arm64 / CPU | tensor | tiny_float32_1d [read_full] | `torchfits` | off | 75.6 μs | 892.6 | fitsio/fitsio_torch | 1.40× |
| macOS arm64 / MPS | tensor | medium_float32_1d [read_full @ mps] | `torchfits_specialized_device` | off | 476.5 μs | 918.0 | fitsio/fitsio_torch_device_specialized | 1.56× |
| macOS arm64 / MPS | tensor | medium_int32_1d [read_full @ mps] | `torchfits_specialized_device` | off | 442.5 μs | 906.4 | fitsio/fitsio_torch_device_specialized | 1.43× |
| macOS arm64 / MPS | tensor | small_int16_3d [read_full @ mps] | `torchfits_specialized_device` | off | 393.2 μs | 911.0 | fitsio/fitsio_torch_device_specialized | 1.39× |
| macOS arm64 / MPS | tensor | small_int64_3d [read_full @ mps] | `torchfits_device` | off | 749.4 μs | 911.0 | fitsio/fitsio_torch_device | 1.34× |

_…and 95 more rows in `torchfits_deficits.csv`._
<!-- BENCH_DEFICITS_END -->

### Published runs by platform

<!-- BENCH_HOSTS_BEGIN -->
_Measured torchfits 1.4.0rc4; run `exhaustive_cpu_20261206_095226`, `exhaustive_cuda_20261206_065511`, `exhaustive_mps_20261206_065722`._

| Platform | Run ID | Rows | Time deficits | Median peak RSS (MB) | Notes |
|---|---|---:|---:|---:|---|
| Linux x86_64 / CPU | `exhaustive_cpu_20261206_095226` | 3057 | 7 | 356.6 | lab + mmap-matrix |
| Linux x86_64 / CUDA | `exhaustive_cuda_20261206_065511` | 4315 | 8 | 907.1 | lab + mmap-matrix + GPU |
| macOS arm64 / MPS | `exhaustive_mps_20261206_065722` | 4227 | 94 | 892.1 | lab + mmap-matrix + GPU |
<!-- BENCH_HOSTS_END -->

### Archive

Runs this page no longer cites are removed from `docs/assets/bench/`; the
last commit that holds them all is `3ee82ce`. They include:
- the 1.0.0rc3, 1.0.0 and 1.2.0rc1 exhaustive runs (2026-07-19, 2026-08-07, 2026-10-07);
- the 2026-07-19 ML loader and MegaCam runs;
- the pre-rc1 `final-1.4.0` scorecard.

Read them with `git show 3ee82ce:docs/assets/bench/<run>/<file>`.
