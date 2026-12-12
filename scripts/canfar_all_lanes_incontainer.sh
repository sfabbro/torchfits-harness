#!/usr/bin/env bash
# Every harness lane that can run inside one CANFAR session.
#
# The matrix lanes answer "does each interpreter compile and pass torchfits?".
# This script answers the other half: the corpus parity gates, the upstream
# replays, the contract/surface/tour gates, the benchmark modules that had no
# lane at all, and the real-archive data paths. Lanes are independent: one red
# lane never hides another's result.
#
# Everything durable goes on the scratch volume (${TORCHFITS_DATA_ROOT}), which
# is mounted across sessions: the corpus and the CFHT samples are fetched once
# and reused by every later lane and every later run.
#
#   canfar create headless images.canfar.net/astroai/base:latest --name \
#     torchfits-lanes --cpu 8 --memory 32 \
#     --env TORCHFITS_LANES=all -- bash -c "<tab-encoded clone + script>"
#
# Env:
#   TORCHFITS_LANES        comma/space list, or "all"                     [all]
#   TORCHFITS_DATA_ROOT    persistent data (corpus, samples, checkout)    [/scratch/torchfits-data]
#   TORCHFITS_HARNESS_RUN_ID                                              [lanes_<UTC>]
#   TORCHFITS_WHEEL        pip spec or path for the subject               [torchfits, latest]
#   TORCHFITS_VERSION      exact release to install (wins over the floor)
#   TORCHFITS_REF          torchfits checkout ref, for examples/oracle    [main]
#   TORCHFITS_REPO_URL     repository of that ref (a fork's pre-tag build) [astroai/torchfits]
#   TORCHFITS_CORPUS_TIER  ci | full                                      [ci]
#   TORCHFITS_LANE_SECS    per-lane wall-clock cap                        [1800]
#   TORCHFITS_GPU          set to 1 by the launcher for GPU lanes
#   TORCHFITS_SCORECARD_RELEASE  release the scorecard compares with: a pip spec
#                          or git+URL@REF, built in the session   [torchfits==1.3.3]
#   TORCHFITS_SWEEP_FILTER   thread-sweep: case_id regex                  [table_large_where|cutout_rice_100]
#   TORCHFITS_SWEEP_VAR      thread-sweep: the variable swept    [TORCHFITS_NUM_THREADS]
#   TORCHFITS_SWEEP_THREADS  thread-sweep: its values (0: unset)  [1,2,4,8,0]
#   TORCHFITS_SWEEP_REPEATS  thread-sweep: passes over the values  [1]
#   TORCHFITS_SWEEP_BUDGET   thread-sweep: seconds per case and value [6]
#   TORCHFITS_EXTRA_SUBJECTS thread-sweep, probe-where/keep/cutout/arc/table: more NAME:SPEC subjects, comma-separated  [unset]
set -uo pipefail

: "${TORCHFITS_HARNESS_RUN_ID:=lanes_$(date -u +%Y%m%d_%H%M%S)}"
SCRATCH="${TMP_SCRATCH_DIR:-/scratch}"
DATA_ROOT="${TORCHFITS_DATA_ROOT:-${SCRATCH}/torchfits-data}"
RUN_DIR="${TORCHFITS_RUN_ROOT:-${SCRATCH}/torchfits-harness}/${TORCHFITS_HARNESS_RUN_ID}"
LOG_DIR="${RUN_DIR}/logs"
mkdir -p "$RUN_DIR" "$LOG_DIR" "$DATA_ROOT"
# /scratch dies with the session: after every lane, copy the run to
# /arc/home/<vos path> and publish it to VOSpace with the session's
# certificate. The launcher fetches from VOSpace, else from /arc (vault and
# /arc are separate services; either can be down).
VOS_DEST="${TORCHFITS_VOS_DEST:-}"
ARC_DEST="${VOS_DEST:+/arc/home/${VOS_DEST#vos:}}"
persist() {
  [[ -n "$VOS_DEST" ]] || return 0
  if [[ -d /arc/home ]]; then
    mkdir -p "$ARC_DEST" && cp -a "$RUN_DIR/." "$ARC_DEST/" \
      || echo "WARN: could not archive ${RUN_DIR} to ${ARC_DEST}"
  fi
  bash scripts/publish_canfar_bench_vos.sh "$RUN_DIR" "$VOS_DEST" > "${RUN_DIR}.publish.log" 2>&1 || {
    echo "WARN: could not publish ${RUN_DIR} to ${VOS_DEST}"
    tail -5 "${RUN_DIR}.publish.log"
  }
}

# The image sets PIXI_HOME=/usr/local/share/pixi, which the job user cannot
# write, so only an explicit TORCHFITS_PIXI_HOME may override scratch. Falling
# back with ${PIXI_HOME:-...} silently kept the read-only image value.
export PIXI_HOME="${TORCHFITS_PIXI_HOME:-${SCRATCH}/torchfits-pixi-home}"
export PIXI_CACHE_DIR="${TORCHFITS_PIXI_CACHE:-${SCRATCH}/torchfits-pixi-cache}"
export PIP_CACHE_DIR="${SCRATCH}/pip-cache"
export TMPDIR="${SCRATCH}/tmp"
export PYTHONNOUSERSITE=1
mkdir -p "$PIXI_HOME" "$PIXI_CACHE_DIR" "$PIP_CACHE_DIR" "$TMPDIR"

CORPUS_TIER="${TORCHFITS_CORPUS_TIER:-ci}"
# The docs tour reads the checkout-relative `benchmarks_data/corpus` path.
# Keeping the override on that layout means the env-aware fixture and the
# documented path resolve to the same file; the old `${DATA_ROOT}/corpus`
# passed the fixture while `torchfits info` reported file-not-found.
export TORCHFITS_CORPUS_DIR="${DATA_ROOT}/benchmarks_data/corpus"
export TORCHFITS_CORPUS_TIER="$CORPUS_TIER"
LANE_SECS="${TORCHFITS_LANE_SECS:-1800}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== torchfits-harness lanes ==="
echo "run_id=${TORCHFITS_HARNESS_RUN_ID} run_dir=${RUN_DIR}"
echo "git=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "data_root=${DATA_ROOT} corpus_tier=${CORPUS_TIER} lane_cap=${LANE_SECS}s"
echo "host=$(hostname) nproc=$(nproc 2>/dev/null || echo '?')"
command -v nvidia-smi >/dev/null && { nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true; }

# --- environment --------------------------------------------------------------
command -v pixi >/dev/null || { echo "FAIL: pixi not on PATH in this image"; exit 1; }
# shellcheck disable=SC1091
. "${REPO_ROOT}/scripts/canfar_pinned_pixi.sh"
use_pinned_pixi || exit 1
python3 --version

# GPU lanes need a CUDA torch before the subject is installed; torchfits is
# built against whatever torch is present, so this cannot be swapped afterwards.
if [[ "${TORCHFITS_GPU:-0}" == "1" ]]; then
  export TORCHFITS_TORCH_INDEX="${TORCHFITS_TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
  echo "--- GPU lanes: torch from ${TORCHFITS_TORCH_INDEX}"
fi

echo "--- pixi install"
pixi install > "${LOG_DIR}/pixi-install.log" 2>&1 || {
  tail -20 "${LOG_DIR}/pixi-install.log"
  echo "FAIL: pixi install"
  exit 1
}
pixi run dev > "${LOG_DIR}/pixi-dev.log" 2>&1 || {
  tail -20 "${LOG_DIR}/pixi-dev.log"
  echo "FAIL: pixi run dev"
  exit 1
}

# From here on the environment's interpreter is driven directly. pixi.lock no
# longer carries torchfits, so `pixi run` would keep the subject, but driving
# one interpreter keeps the reported and the tested subject the same.
ENV_PY="$(pixi run python -c 'import sys; print(sys.executable)' | tail -1)"
echo "env python: ${ENV_PY}"
# The wheel's console script lands in the environment's bin, which is not on
# PATH when the interpreter is invoked by absolute path. The docs tour runs
# `torchfits`, so without this it errors on a missing console script.
export PATH="$(dirname "$ENV_PY"):${PATH}"

if [[ -n "${TORCHFITS_TORCH_INDEX:-}" ]]; then
  echo "--- installing torch from ${TORCHFITS_TORCH_INDEX}"
  # --force-reinstall: the environment already carries torch at the same
  # version, so a plain install prints "already satisfied" and leaves the CPU
  # build in place, which then reports cuda False on an H100 session.
  "$ENV_PY" -m pip install -q --no-cache-dir --force-reinstall \
    "torch==${TORCHFITS_TORCH:-2.14.1}" \
    --index-url "${TORCHFITS_TORCH_INDEX}" > "${LOG_DIR}/torch.log" 2>&1 || {
    tail -20 "${LOG_DIR}/torch.log"
    echo "FAIL: torch install"
    exit 1
  }
fi

if [[ -n "${TORCHFITS_WHEEL:-}" ]]; then
  WHEEL_SPEC="$TORCHFITS_WHEEL"
elif [[ -n "${TORCHFITS_VERSION:-}" ]]; then
  WHEEL_SPEC="torchfits==${TORCHFITS_VERSION}"
else
  # Unpinned: the latest release is the default subject.
  WHEEL_SPEC="torchfits"
fi
# The CFITSIO oracle, the direct microbench and a subject built from source all
# `find_package(ZLIB REQUIRED)`,
# and the image ships the zlib runtime without headers. Without a prefix the
# configure fails and the oracle tests turn into silent skips, which is how a
# lane can look green while proving nothing about pure CFITSIO.
ensure_zlib() {
  local prefix
  for prefix in "${CONDA_PREFIX:-}" /usr/local /usr; do
    [[ -n "$prefix" && -f "${prefix}/include/zlib.h" ]] && {
      export ZLIB_ROOT="$prefix"
      echo "zlib: ${prefix}"
      return 0
    }
  done
  prefix="${DATA_ROOT}/deps/zlib"
  if [[ ! -f "${prefix}/include/zlib.h" ]]; then
    local src="${DATA_ROOT}/deps/src"
    mkdir -p "$src" "$prefix"
    echo "--- building zlib 1.3.1 into ${prefix}"
    curl -fsSL https://github.com/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.gz \
      | tar -xz -C "$src" || return 1
    ( cd "${src}/zlib-1.3.1" && ./configure --prefix="$prefix" >/dev/null \
        && make -j"$(nproc)" >/dev/null && make install >/dev/null ) || return 1
  fi
  export ZLIB_ROOT="$prefix"
  echo "zlib: ${prefix}"
}

# bzip2 likewise: without bzlib.h and a position-independent libbz2.a the
# vendored CFITSIO compiles the BZIP2_1 codec and .bz2 reads out, so a subject
# built from source covers less than the wheels (built with bzip2-devel) and
# the bzip2 tests skip. torchfits' CMake takes the prefix from ENV{PREFIX},
# which is set on each source build below rather than exported (other builds
# read PREFIX too). Not fatal: without it those tests skip.
BZIP2_PREFIX=""
ensure_bzip2() {
  local prefix env_prefix
  env_prefix="$(cd "$(dirname "$ENV_PY")/.." && pwd)"
  for prefix in "$env_prefix" "${CONDA_PREFIX:-}" /usr/local /usr; do
    [[ -n "$prefix" && -f "${prefix}/include/bzlib.h" ]] || continue
    if [[ -e "${prefix}/lib/libbz2.a" || -e "${prefix}/lib64/libbz2.a" ]]; then
      BZIP2_PREFIX="$prefix"
      echo "bzip2: ${prefix}"
      return 0
    fi
  done
  prefix="${DATA_ROOT}/deps/bzip2"
  if [[ ! -f "${prefix}/include/bzlib.h" ]]; then
    local src="${DATA_ROOT}/deps/src"
    mkdir -p "$src"
    echo "--- building bzip2 1.0.8 into ${prefix}"
    curl -fsSL https://sourceware.org/pub/bzip2/bzip2-1.0.8.tar.gz \
      | tar -xz -C "$src" || return 1
    # -fPIC: CMake links the archive into a shared library, and bzip2's own
    # Makefile does not pass it (the link then fails on x86_64).
    ( cd "${src}/bzip2-1.0.8" \
        && make -j"$(nproc)" CFLAGS="-O2 -fPIC -D_FILE_OFFSET_BITS=64" >/dev/null \
        && make install PREFIX="$prefix" >/dev/null ) || return 1
  fi
  BZIP2_PREFIX="$prefix"
  echo "bzip2: ${prefix}"
}

ensure_cfitsio_build_deps() {
  ensure_zlib || return 1
  ensure_bzip2 || echo "WARN: no bzip2 for source builds; BZIP2_1 and .bz2 are compiled out"
}

echo "subject spec: ${WHEEL_SPEC}"
case "$WHEEL_SPEC" in
  git+* | *.tar.gz | */) ensure_cfitsio_build_deps || { echo "FAIL: zlib for the source build"; exit 1; } ;;
esac
PREFIX="$BZIP2_PREFIX" "$ENV_PY" -m pip install -q --no-cache-dir --no-deps "$WHEEL_SPEC" \
  > "${LOG_DIR}/subject.log" 2>&1 || {
  tail -20 "${LOG_DIR}/subject.log"
  echo "FAIL: subject install ${WHEEL_SPEC}"
  exit 1
}
"$ENV_PY" - <<'PY'
import torch, torchfits
import torchfits._C as _C
print("subject:", torchfits.__version__, "torch", torch.__version__,
      "cuda", torch.cuda.is_available(), "bzip2", getattr(_C, "HAS_BZIP2", None))
PY

# A torchfits checkout is needed by three things that deliberately live outside
# the wheel: the vendored CFITSIO the oracle compiles against, the example
# gallery, and the real-data tests. It is not the subject - the wheel is.
# One directory per commit: the data root outlives sessions, and a checkout
# left at another commit (another ref, or a tag since moved) must never
# supply this run's examples or tests. TORCHFITS_REPO_URL points at a fork,
# e.g. for a pre-tag build tagged there.
TF_REF="${TORCHFITS_REF:-main}"
TF_URL="${TORCHFITS_REPO_URL:-https://github.com/astroai/torchfits.git}"
TF_SHA="$(git ls-remote "$TF_URL" "$TF_REF" "${TF_REF}^{}" | awk 'NR==1{f=$1} /\^\{\}$/{p=$1} END{print (p ? p : f)}')"
[[ -n "$TF_SHA" || -n "${TORCHFITS_SOURCE:-}" ]] || { echo "FAIL: ${TF_REF} not found at ${TF_URL}"; exit 1; }
TF_DIR="${TORCHFITS_SOURCE:-${DATA_ROOT}/src/torchfits-${TF_SHA:0:12}}"
if [[ ! -f "${TF_DIR}/pyproject.toml" ]]; then
  mkdir -p "$(dirname "$TF_DIR")"
  echo "--- cloning torchfits ${TF_REF} into ${TF_DIR}"
  git clone --depth 1 --branch "${TF_REF}" \
    "$TF_URL" "$TF_DIR" \
    > "${LOG_DIR}/clone-torchfits.log" 2>&1 || {
    tail -10 "${LOG_DIR}/clone-torchfits.log"
    echo "FAIL: clone torchfits"
    exit 1
  }
else
  echo "--- reusing torchfits checkout ${TF_DIR}"
fi
export TORCHFITS_SOURCE="$TF_DIR"

# extern/cfitsio is gitignored and generated by the checkout's vendor script, so
# a fresh clone has no vendored tree: without it the oracle and the direct
# microbench both skip, which reads as green while proving nothing.
if [[ ! -f "${TF_DIR}/extern/cfitsio/CMakeLists.txt" ]]; then
  echo "--- vendoring CFITSIO into ${TF_DIR}/extern (this is what CI runs)"
  ( cd "$TF_DIR" && bash extern/vendor.sh --cfitsio-version extern/VERSIONS.txt ) \
    > "${LOG_DIR}/vendor-cfitsio.log" 2>&1 || {
    tail -15 "${LOG_DIR}/vendor-cfitsio.log"
    echo "FAIL: CFITSIO vendoring"
    exit 1
  }
fi

# Keep the data on the scratch volume. Both repositories look for
# benchmarks_data/ under their own root, so point theirs at the shared tree.
# Anything already there is left alone: on a developer machine that path is the
# 15 GB corpus (often itself a symlink), and a lane run must never repoint it.
# A fresh CANFAR clone has nothing at that path, which is the case this covers.
SHARED_BENCH_DATA="${DATA_ROOT}/benchmarks_data"
mkdir -p "$SHARED_BENCH_DATA"
for root in "$REPO_ROOT" "$TF_DIR"; do
  target="${root}/benchmarks_data"
  if [[ -e "$target" || -L "$target" ]]; then
    echo "--- keeping existing ${target}"
  else
    ln -sfn "$SHARED_BENCH_DATA" "$target"
    echo "--- data: ${target} -> ${SHARED_BENCH_DATA}"
  fi
done

# --- lane helpers -------------------------------------------------------------
fail=0
declare -a RESULTS=()

pytest_lane() {
  "$ENV_PY" -m pytest "$@" -q -p no:cacheprovider
}

# A lane that hangs must not take the session's other lanes with it, so each one
# runs in the background under a watchdog. Lanes are pytest runs and benchmark
# modules: anything still alive at the cap is hung, not slow.
run_with_cap() {
  local secs="$1" fn="$2" waited=0 pid
  "$fn" &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    if (( waited >= secs )); then
      # The benchmark runs as a child of this subshell, so killing the subshell
      # alone would leave it writing to the log while the next lane starts.
      # Children first, then the subshell itself.
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
      sleep 5
      pkill -KILL -P "$pid" 2>/dev/null || true
      kill -KILL "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
      return 124
    fi
    sleep 5
    waited=$(( waited + 5 ))
  done
  wait "$pid"
}

fetch_corpus() {
  "$ENV_PY" scripts/fetch_corpus.py --tier "$CORPUS_TIER" || return 1
  "$ENV_PY" scripts/fetch_corpus.py --tier "$CORPUS_TIER" --verify || return 1
}

fetch_real_data() {
  local sample
  # The calibration frames are not optional for the denoise lane: it needs two
  # dark frames and otherwise writes zero rows while still exiting 0.
  for sample in fetch_cfht_megacam_sample fetch_cfht_megapipe_sample fetch_cfht_calib_frames; do
    if ! bash "${TF_DIR}/scripts/${sample}.sh"; then
      echo "FAIL: ${sample}"
      return 1
    fi
  done
  find "$SHARED_BENCH_DATA" -name '*.fits*' | wc -l
}

# --- lanes --------------------------------------------------------------------
lane_corpus() {
  fetch_corpus || return 1
  ensure_cfitsio_build_deps || return 1
  # Build the oracle explicitly: if it cannot be built the tests skip, and a
  # skipped oracle is the one outcome this lane must never report as a pass.
  echo "--- building the pure-CFITSIO value oracle"
  "$ENV_PY" scripts/build_cfitsio_oracle.py || return 1
  pytest_lane tests/test_corpus_manifest.py tests/test_corpus_parity.py \
    tests/test_operation_matrix.py tests/test_write_parity.py \
    tests/test_cfitsio_oracle.py tests/test_astropy_corpus_diff.py
}

lane_replay() {
  pytest_lane tests/test_replay_fitsio.py tests/test_replay_astropy.py \
    tests/test_replay_cfitsio.py tests/test_replay_ccfits.py \
    tests/test_replay_elefits.py tests/test_replay_qfits.py \
    tests/test_replay_sfitsio.py tests/test_upstream_parity_inventory.py
}

lane_contract() {
  pytest_lane tests/test_bench_corpus.py tests/test_cli_suite.py \
    tests/test_public_surface.py tests/test_tour.py
}

lane_surface() {
  "$ENV_PY" scripts/surface_report.py
}

lane_coverage() {
  pytest_lane tests --cov=torchfits --cov-report=term:skip-covered \
    --cov-report="html:${RUN_DIR}/python-coverage"
}

lane_perf() {
  pytest_lane tests -m performance
}

lane_examples() {
  local rc=0 f
  if [[ -f "${TF_DIR}/examples/test_examples.py" ]]; then
    TORCHFITS_EXAMPLE_FAST=1 "$ENV_PY" "${TF_DIR}/examples/test_examples.py" || rc=1
  else
    echo "FAIL: no example gallery in ${TF_DIR}"
    rc=1
  fi
  for f in examples/example_*.py; do
    [[ -f "$f" ]] || continue
    echo "--- example ${f}"
    "$ENV_PY" "$f" || rc=1
  done
  return $rc
}

lane_real_data() {
  fetch_real_data || return 1
  # Those two files are torchfits' own and need its environment: its conftest
  # puts the checkout's src/ first, and the compiled _C extension only resolves
  # from an interpreter where torchfits was built in place. The env persists on
  # the scratch volume, so only the first run pays for the build.
  if ! ( cd "$TF_DIR" && pixi run python -c 'import torchfits._C' ) >/dev/null 2>&1; then
    echo "--- building the torchfits dev environment in ${TF_DIR}"
    ( cd "$TF_DIR" && pixi install && pixi run dev ) || return 1
  fi
  ( cd "$TF_DIR" && pixi run python -m pytest \
      tests/test_real_data_reads.py tests/test_core_library_real_data.py \
      -q -p no:cacheprovider ) || return 1
  pytest_lane tests/test_reads_real_data.py
}

lane_bench_cpu() {
  local rc=0
  "$ENV_PY" -m benchmarks.bench_corpus --tier "$CORPUS_TIER" \
    --output-dir "${RUN_DIR}/bench-corpus" || rc=1
  "$ENV_PY" benchmarks/bench_metadata.py --out "${RUN_DIR}/metadata_results.csv" || rc=1
  "$ENV_PY" benchmarks/bench_arrow_tables.py \
    --output "${RUN_DIR}/table_arrow_results.csv" || rc=1
  "$ENV_PY" scripts/api_overhead.py --json "${RUN_DIR}/api-overhead.json" || rc=1
  return $rc
}

lane_bench_ml() {
  "$ENV_PY" benchmarks/bench_ml_loader.py --n-files 20 --epochs 1 --repeats 1 \
    --run-id "${TORCHFITS_HARNESS_RUN_ID}" \
    --output "${RUN_DIR}/ml_results.csv"
}

lane_bench_megacam() {
  fetch_real_data || return 1
  # MegaCam frames are 1.6 GB each and every case re-reads whole HDUs, so the
  # lane is bounded: the first file proves the code path, more files only add
  # wall-clock. Raise TORCHFITS_MEGACAM_FILES for a longer measurement.
  local data="${SHARED_BENCH_DATA}/cfht_megacam" rc=0
  local files="${TORCHFITS_MEGACAM_FILES:-3}" hdus="${TORCHFITS_MEGACAM_HDUS:-2}"
  "$ENV_PY" benchmarks/bench_megacam_cutouts.py --data-dir "$data" \
    --max-files "$files" --max-hdus "$hdus" \
    --run-id "${TORCHFITS_HARNESS_RUN_ID}" || rc=1
  "$ENV_PY" benchmarks/bench_median_stack.py --data-dir "$data" \
    --max-files "$files" --max-hdus "$hdus" \
    --run-id "${TORCHFITS_HARNESS_RUN_ID}" || rc=1
  "$ENV_PY" benchmarks/bench_http_stream.py --data-dir "$data" \
    --max-files 2 --max-hdus 1 \
    --run-id "${TORCHFITS_HARNESS_RUN_ID}" || rc=1
  "$ENV_PY" benchmarks/bench_science_pipeline.py --data-dir "$data" \
    --max-files 2 --max-hdus 1 --cutouts-per-file 2 --threads 4 \
    --run-id "${TORCHFITS_HARNESS_RUN_ID}" || rc=1
  return $rc
}

lane_bench_gpu() {
  if ! command -v nvidia-smi >/dev/null; then
    echo "FAIL: no GPU in this session"
    return 1
  fi
  local rc=0
  "$ENV_PY" benchmarks/bench_gpu_memory.py || rc=1
  fetch_real_data || return 1
  "$ENV_PY" benchmarks/bench_denoise.py \
    --data-dir "${SHARED_BENCH_DATA}/cfht_megacam" --max-files 4 --max-hdus 1 \
    --epochs 1 --run-id "${TORCHFITS_HARNESS_RUN_ID}" || rc=1
  return $rc
}

# The release scorecard is judged against a floor measured in the same
# session, on the same subject: run noise-floor first, then scorecard
# (TORCHFITS_LANES=noise-floor,scorecard; each takes about an hour, so raise
# TORCHFITS_LANE_SECS). Neither is in "all": they need a quiet session.
SESSION_FLOOR="${RUN_DIR}/gate-noise-floor-$(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m).csv"

lane_noise_floor() {
  "$ENV_PY" scripts/bench_noise_floor.py --subject installed --suite standard \
    --output-dir "${RUN_DIR}/noise-floor" -o "$SESSION_FLOOR"
}

# The subject against the scorecard's release, case by case, for each value of
# one environment variable (TORCHFITS_SWEEP_VAR, default the native pool size;
# the value 0 leaves it unset), in one session. On a CPU-limited host (a
# container or batch job) this separates a thread-count or wait-policy effect
# from a code one; one session, because CANFAR sessions differ by 15-30 %
# between each other.
# Each step also logs the cgroup's cpu.stat before and after (throttled
# periods and time: a pool that burns the session's CPU quota shows there),
# and TORCHFITS_SWEEP_REPEATS repeats the whole sweep (the host drifts).
lane_thread_sweep() {
  local n r rc=0 var="${TORCHFITS_SWEEP_VAR:-TORCHFITS_NUM_THREADS}"
  local values="${TORCHFITS_SWEEP_THREADS:-1,2,4,8,0}"
  local out="${RUN_DIR}/thread-sweep" spec extra=()
  mkdir -p "$out"
  resolve_release || return 1
  resolve_extra_subjects || return 1
  for spec in ${EXTRA_SUBJECTS[@]+"${EXTRA_SUBJECTS[@]}"}; do extra+=(--subject "$spec"); done
  for ((r = 1; r <= ${TORCHFITS_SWEEP_REPEATS:-1}; r++)); do
    for n in ${values//,/ }; do
      local setting=(env -u "$var")
      [[ "$n" == 0 ]] || setting=(env "${var}=${n}")
      echo "${var}=${n} repeat=${r} before $(tr '\n' ' ' < /sys/fs/cgroup/cpu.stat 2>/dev/null)" >> "${out}/cpu_stat.log"
      "${setting[@]}" "$ENV_PY" benchmarks/bench_ab.py --suite standard \
        --case-budget "${TORCHFITS_SWEEP_BUDGET:-6}" \
        --filter "${TORCHFITS_SWEEP_FILTER:-table_large_where|cutout_rice_100}" \
        --subject candidate=installed \
        --subject "release=${RELEASE_SPEC}" \
        ${extra[@]+"${extra[@]}"} \
        --run-id "${var}_${n}_r${r}" --output-dir "$out" || rc=1
      echo "${var}=${n} repeat=${r} after $(tr '\n' ' ' < /sys/fs/cgroup/cpu.stat 2>/dev/null)" >> "${out}/cpu_stat.log"
    done
  done
  return "$rc"
}

# TORCHFITS_EXTRA_SUBJECTS: more NAME:SPEC subjects (comma-separated, split
# at the first colon; a wheel URL or git+URL@REF, a branch or tag such as a
# fork's) for the thread-sweep and probe-where/-keep/-cutout lanes, timed alongside the
# installed subject and the release. Not NAME=SPEC: the platform drops an
# --env value that contains `=`. A git+ subject is built into a wheel once
# per run (zlib headers exported in the lane's own shell), so every lane and
# step times one build. EXTRA_SUBJECTS holds them as NAME=SPEC (bench_ab's form).
EXTRA_SUBJECTS=()
resolve_extra_subjects() {
  local item spec name wheels
  [[ ${#EXTRA_SUBJECTS[@]} -eq 0 ]] || return 0
  local all="${TORCHFITS_EXTRA_SUBJECTS:-}"
  for item in ${all//,/ }; do
    name="${item%%:*}"
    spec="${name}=${item#*:}"
    if [[ "${item#*:}" == git+*@* ]]; then
      spec="${name}=$(build_git_subject "$name" "${item#*:git+}")" || return 1
    fi
    EXTRA_SUBJECTS+=("$spec")
  done
}

# build_git_subject NAME URL@REF: print the path of a wheel of URL at REF,
# built once per run. A clean clone has no extern/cfitsio, so it is vendored
# as the lane's own checkout is. Lanes run in their own shells: a later lane
# reuses the wheel an earlier one built in this run.
build_git_subject() {
  local name="$1" url="$2"
  local src="${RUN_DIR}/_wheels/${name}-src" wheels="${RUN_DIR}/_wheels/${name}"
  ensure_cfitsio_build_deps >&2 || return 1
  mkdir -p "$wheels"
  ls "$wheels"/torchfits-*.whl >/dev/null 2>&1 || {
    git clone --depth 1 --branch "${url##*@}" "${url%@*}" "$src" \
      && (cd "$src" && bash extern/vendor.sh --cfitsio-version extern/VERSIONS.txt) \
      && PREFIX="$BZIP2_PREFIX" "$ENV_PY" -m pip wheel --no-deps -w "$wheels" "$src"
  } > "${LOG_DIR}/build-${name}.log" 2>&1 || { tail -20 "${LOG_DIR}/build-${name}.log" >&2; return 1; }
  ls "$wheels"/torchfits-*.whl | head -1
}

# RELEASE_SPEC: TORCHFITS_SCORECARD_RELEASE as the lanes install it. A
# git+URL@REF release (no '=' for the platform to drop) is built here like a
# git+ extra subject, so a source-built candidate is compared with a release
# built by the same compiler in the same session. A PyPI wheel is not
# like-for-like there: on one CANFAR node the 1.4.0 wheel ran about 7 %
# faster than both source builds on every case, single system calls
# included (probe-cutout, 2026-12-12).
RELEASE_SPEC=""
resolve_release() {
  [[ -z "$RELEASE_SPEC" ]] || return 0
  local spec="${TORCHFITS_SCORECARD_RELEASE:-torchfits==1.3.3}"
  if [[ "$spec" == git+*@* ]]; then
    spec="$(build_git_subject release "${spec#git+}")" || return 1
  fi
  RELEASE_SPEC="$spec"
}

# A subject venv sees this environment's site-packages: a wheel of the same
# version as the installed subject is installed with --force-reinstall, and
# this fails a venv that still imports torchfits from outside itself.
subject_from_venv() {
  "${1}/bin/python" - "$1" <<'PY'
import os, sys, torchfits
venv = os.path.realpath(sys.argv[1])
where = os.path.realpath(torchfits.__file__)
if not where.startswith(venv + os.sep):
    sys.exit(f"FAIL: subject venv {venv} imports torchfits from {where}")
PY
}

# Decompose a filtered table read (scripts/probe_where.py) under the subject,
# the scorecard's release and TORCHFITS_EXTRA_SUBJECTS, for each
# TORCHFITS_SWEEP_THREADS value, TORCHFITS_SWEEP_REPEATS times: where they
# differ on this host. Records the host's CPU model in cpu.txt.
# probe-keep runs the probe's keep suite instead: where at 5-93% keep on
# 200k- and 1M-row tables, the scan's cost against its hit rate.
lane_probe_where() { probe_lane where; }
lane_probe_keep() { probe_lane keep; }
probe_lane() {
  local suite="$1" n r py spec rc=0 out="${RUN_DIR}/probe-$1"
  local specs pythons=("$ENV_PY") labels=(candidate)
  mkdir -p "$out"
  resolve_release || return 1
  specs=("release=${RELEASE_SPEC}")
  grep -m1 "model name" /proc/cpuinfo > "${out}/cpu.txt" 2>/dev/null || true
  resolve_extra_subjects || return 1
  for spec in ${EXTRA_SUBJECTS[@]+"${EXTRA_SUBJECTS[@]}"}; do specs+=("$spec"); done
  for spec in "${specs[@]}"; do
    local venv="${out}/venv-${spec%%=*}"
    "$ENV_PY" -m venv --system-site-packages "$venv" || return 1
    "${venv}/bin/python" -m pip install --quiet --no-deps --force-reinstall "${spec#*=}" \
      > "${LOG_DIR}/probe-subject-${spec%%=*}.log" 2>&1 || return 1
    subject_from_venv "$venv" || return 1
    pythons+=("${venv}/bin/python")
    labels+=("${spec%%=*}")
  done
  for ((r = 1; r <= ${TORCHFITS_SWEEP_REPEATS:-1}; r++)); do
    local values="${TORCHFITS_SWEEP_THREADS:-1,0}"
    for n in ${values//,/ }; do
      for py in "${!pythons[@]}"; do
        local setting=(env -u TORCHFITS_NUM_THREADS)
        [[ "$n" == 0 ]] || setting=(env "TORCHFITS_NUM_THREADS=${n}")
        "${setting[@]}" "${pythons[$py]}" scripts/probe_where.py --suite "$suite" \
          --fixtures "${out}/fixtures" --label "${labels[$py]}" --out "${out}/probe.jsonl" || rc=1
      done
    done
  done
  return "$rc"
}

# probe-numa: does a table read run at two speeds per process because of
# where its threads run relative to the file's pages? The cases in
# TORCHFITS_SWEEP_FILTER (TORCHFITS_SWEEP_BUDGET s each), subject vs release,
# with the whole run pinned (taskset) to each NUMA node's CPUs in turn, then
# unpinned, TORCHFITS_SWEEP_REPEATS passes. One fixture set, written by the
# first run (pinned to the first node), so its pages sit on that node; kept
# out of the run directory, which is persisted. The node layout and lscpu go
# to nodes.txt.
lane_probe_numa() {
  local out="${RUN_DIR}/probe-numa" r node rc=0 d nodes=()
  mkdir -p "$out"
  command -v taskset >/dev/null || { echo "FAIL: no taskset"; return 1; }
  resolve_release || return 1
  for d in /sys/devices/system/node/node[0-9]*; do [[ -d "$d" ]] && nodes+=("${d##*node}"); done
  { lscpu; grep -i allowed_list /proc/self/status
    for node in "${nodes[@]}"; do echo "node${node}: $(cat "/sys/devices/system/node/node${node}/cpulist")"; done
  } > "${out}/nodes.txt" 2>&1
  for ((r = 1; r <= ${TORCHFITS_SWEEP_REPEATS:-3}; r++)); do
    for node in "${nodes[@]}" unpinned; do
      local pin=()
      [[ "$node" == unpinned ]] || pin=(taskset -c "$(cat "/sys/devices/system/node/node${node}/cpulist")")
      ${pin[@]+"${pin[@]}"} "$ENV_PY" benchmarks/bench_ab.py --suite standard \
        --case-budget "${TORCHFITS_SWEEP_BUDGET:-20}" \
        --filter "${TORCHFITS_SWEEP_FILTER:-table_large_read|table_large_projection}" \
        --fixtures-dir "${SCRATCH}/probe-numa-fixtures" \
        --subject candidate=installed \
        --subject "release=${RELEASE_SPEC}" \
        --run-id "node_${node}_r${r}" --output-dir "$out" || rc=1
    done
  done
  return "$rc"
}

# probe-alloc: why do some cases lose to fitsio on CANFAR hosts only? The
# candidate against astropy, fitsio and cfitsio (bench_ab --peers) on the
# standard-suite cases in TORCHFITS_SWEEP_FILTER plus the "probe" suite
# (loader_epoch_64 with the dataset's mmap "auto" and off), under three
# settings, interleaved, TORCHFITS_SWEEP_REPEATS passes:
#   default   glibc malloc as shipped
#   keep      malloc keeps freed memory (no mmap'd chunks up to 32 MiB, no
#             trim), so a buffer freed by one call is reused by the next
#             instead of being unmapped and faulted in again
#   threads1  TORCHFITS_NUM_THREADS=1
# GLIBC_TUNABLES is set here: CANFAR drops --env values containing '='.
lane_probe_alloc() {
  local out="${RUN_DIR}/probe-alloc" r setting rc=0
  local keep="glibc.malloc.mmap_threshold=33554432:glibc.malloc.trim_threshold=17179869184"
  local filter="${TORCHFITS_SWEEP_FILTER:-^(loader_epoch_64|cutout_large_64|image_write_float32|image_small_int16|image_large_float32)\$}"
  mkdir -p "$out"
  { lscpu; ldd --version | head -1; grep -i allowed_list /proc/self/status
    cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null; } > "${out}/host.txt" 2>&1
  for ((r = 1; r <= ${TORCHFITS_SWEEP_REPEATS:-3}; r++)); do
    for setting in default keep threads1; do
      local env_=(env -u GLIBC_TUNABLES -u TORCHFITS_NUM_THREADS)
      [[ "$setting" == keep ]] && env_+=("GLIBC_TUNABLES=${keep}")
      [[ "$setting" == threads1 ]] && env_+=("TORCHFITS_NUM_THREADS=1")
      local args=(--peers --case-budget "${TORCHFITS_SWEEP_BUDGET:-20}"
        --fixtures-dir "${SCRATCH}/probe-alloc-fixtures" --subject candidate=installed)
      "${env_[@]}" "$ENV_PY" benchmarks/bench_ab.py --suite standard --filter "$filter" \
        "${args[@]}" --run-id "${setting}_standard_r${r}" --output-dir "$out" || rc=1
      "${env_[@]}" "$ENV_PY" benchmarks/bench_ab.py --suite probe \
        "${args[@]}" --run-id "${setting}_probe_r${r}" --output-dir "$out" || rc=1
    done
  done
  return "$rc"
}

# probe-cutout: which way of reading one cutout beats fitsio on this host?
# cutout_large_64 under each value of TORCHFITS_SUBSET_ONESHOT in
# TORCHFITS_SWEEP_THREADS (a probe build's switch: 0 maps the whole image
# with WILLNEED, 1 maps it without advice, 2 preads the window's rows, 3 reads
# through fits_read_subset), then the standard-suite cases in
# TORCHFITS_SWEEP_FILTER once, for the installed subject, every
# TORCHFITS_EXTRA_SUBJECTS build and the peers (bench_ab --peers),
# TORCHFITS_SWEEP_REPEATS passes; each pass also runs scripts/probe_cutout.py
# under every subject (the cutout and a small read split into open, read and
# checks, against fitsio, and single system calls timed on this host). With
# strace in the image, strace -c counts the system calls of 500 cutouts and
# 500 small reads per subject and of fitsio's. The kernel, transparent huge
# pages and the scratch file system go to host.txt.
lane_probe_cutout() {
  local out="${RUN_DIR}/probe-cutout" r v i op spec rc=0 subjects=(--subject candidate=installed)
  local values="${TORCHFITS_SWEEP_THREADS:-0,1,2,3}"
  local filter="${TORCHFITS_SWEEP_FILTER:-image_small_int16|loader_epoch_64}"
  local fixtures="${SCRATCH}/probe-cutout-fixtures"
  local pythons=("$ENV_PY") labels=(candidate)
  mkdir -p "$out"
  { uname -r; lscpu; cat /sys/kernel/mm/transparent_hugepage/enabled; df -T "$SCRATCH"; } > "${out}/host.txt" 2>&1
  resolve_extra_subjects || return 1
  for spec in ${EXTRA_SUBJECTS[@]+"${EXTRA_SUBJECTS[@]}"}; do
    subjects+=(--subject "$spec")
    local venv="${out}/venv-${spec%%=*}"
    "$ENV_PY" -m venv --system-site-packages "$venv" || return 1
    "${venv}/bin/python" -m pip install --quiet --no-deps --force-reinstall "${spec#*=}" \
      > "${LOG_DIR}/probe-subject-${spec%%=*}.log" 2>&1 || return 1
    subject_from_venv "$venv" || return 1
    pythons+=("${venv}/bin/python")
    labels+=("${spec%%=*}")
  done
  local args=(--peers --case-budget "${TORCHFITS_SWEEP_BUDGET:-20}"
    --fixtures-dir "${fixtures}" "${subjects[@]}")
  for ((r = 1; r <= ${TORCHFITS_SWEEP_REPEATS:-3}; r++)); do
    for v in ${values//,/ }; do
      env "TORCHFITS_SUBSET_ONESHOT=${v}" "$ENV_PY" benchmarks/bench_ab.py --suite standard \
        --filter '^cutout_large_64$' "${args[@]}" --run-id "oneshot${v}_r${r}" --output-dir "$out" || rc=1
    done
    "$ENV_PY" benchmarks/bench_ab.py --suite standard --filter "$filter" \
      "${args[@]}" --run-id "cases_r${r}" --output-dir "$out" || rc=1
    for i in "${!pythons[@]}"; do
      "${pythons[$i]}" scripts/probe_cutout.py --fixtures "${fixtures}/split" \
        --modes "$values" --label "${labels[$i]}" --out "${out}/probe.jsonl" || rc=1
    done
  done
  if command -v strace >/dev/null; then
    for i in "${!pythons[@]}"; do
      for op in read_subset:0 read_subset:1 read_subset:2 small_read fitsio_cutout fitsio_small; do
        strace -f -c -o "${out}/strace-${labels[$i]}-${op/:/}.txt" "${pythons[$i]}" \
          scripts/probe_cutout.py --fixtures "${fixtures}/split" --loop "$op" --n 500 || true
      done
    done
  else
    echo "no strace in the image" > "${out}/strace-none.txt"
  fi
  return "$rc"
}

# probe-arc: cutouts from a 1.6 GB float32 mosaic on /arc (CephFS) and on
# /scratch, cold (the file's pages dropped from the page cache) and warm, by
# torchfits.read_subset, open_subset_reader, fitsio, astropy and plain preads
# (scripts/probe_arc.py). The installed subject and the peers and preads
# run under the lane's env; every TORCHFITS_EXTRA_SUBJECTS build runs the two
# torchfits arms. The mosaic stays in TFH_ARC_PROBE_DIR for the next run.
#   TFH_ARC_PROBE_DIR   [/arc/projects/astroai/tfh-bench/arcprobe]
lane_probe_arc() {
  local out="${RUN_DIR}/probe-arc" i spec rc=0
  local arc="${TFH_ARC_PROBE_DIR:-/arc/projects/astroai/tfh-bench/arcprobe}"
  local scratch="${SCRATCH}/arcprobe"
  local pythons=("$ENV_PY") labels=(candidate)
  mkdir -p "$out" "$arc" "$scratch" || return 1
  { uname -r; grep -E ' /arc| /scratch' /proc/mounts; stat -f -c '%n %T' "$arc" "$scratch"
    df -h "$arc" "$scratch"; } > "${out}/host.txt" 2>&1
  resolve_extra_subjects || return 1
  for spec in ${EXTRA_SUBJECTS[@]+"${EXTRA_SUBJECTS[@]}"}; do
    local venv="${out}/venv-${spec%%=*}"
    "$ENV_PY" -m venv --system-site-packages "$venv" || return 1
    "${venv}/bin/python" -m pip install --quiet --no-deps --force-reinstall "${spec#*=}" \
      > "${LOG_DIR}/probe-arc-subject-${spec%%=*}.log" 2>&1 || return 1
    subject_from_venv "$venv" || return 1
    pythons+=("${venv}/bin/python")
    labels+=("${spec%%=*}")
  done
  for i in "${!pythons[@]}"; do
    local arms=()
    [[ $i -eq 0 ]] || arms=(--arms tf_once,tf_reader)
    "${pythons[$i]}" scripts/probe_arc.py --dirs "${arc},${scratch}" --label "${labels[$i]}" \
      --out "${out}/probe.jsonl" ${arms[@]+"${arms[@]}"} || rc=1
  done
  return "$rc"
}

# probe-table: the scorecard's full table read (table_large_read, 200k rows x
# 8 columns) per call, with its page faults, in fresh processes under four
# glibc allocator settings (scripts/probe_table.py), for the installed
# subject and every TORCHFITS_EXTRA_SUBJECTS build. Records the host's
# transparent hugepage settings and glibc (not in "all").
lane_probe_table() {
  local out="${RUN_DIR}/probe-table" spec subjects=(--subject "candidate=${ENV_PY}")
  mkdir -p "$out" || return 1
  resolve_extra_subjects || return 1
  for spec in ${EXTRA_SUBJECTS[@]+"${EXTRA_SUBJECTS[@]}"}; do
    local venv="${out}/venv-${spec%%=*}"
    "$ENV_PY" -m venv --system-site-packages "$venv" || return 1
    "${venv}/bin/python" -m pip install --quiet --no-deps --force-reinstall "${spec#*=}" \
      > "${LOG_DIR}/probe-table-subject-${spec%%=*}.log" 2>&1 || return 1
    subject_from_venv "$venv" || return 1
    subjects+=(--subject "${spec%%=*}=${venv}/bin/python")
  done
  "$ENV_PY" scripts/probe_table.py "${subjects[@]}" \
    --fixtures-dir "${SCRATCH}/probe-table-fixtures" --out "${out}/probe.jsonl"
}

# probe-solo: the candidate's table reads run at two speeds on CANFAR hosts
# (table_large_read 1.1-1.3 ms, or 2.3-2.6 in every scorecard session of
# 1.4.0rc4 rc4r7/rc4r8, never on GitHub or macOS). Is the slow mode the
# candidate's own process history, or 1.3.3 running beside it? The standard
# suite (TORCHFITS_SWEEP_BUDGET s per case, the scorecard's eight rounds) for
# the candidate alone, the release alone, then both, TORCHFITS_SWEEP_REPEATS
# passes, with every call's page faults (TFH_AB_RUSAGE=1: metrics.csv) and
# the cgroup's cpu.stat around each run.
lane_probe_solo() {
  local out="${RUN_DIR}/probe-solo" r who rc=0
  local release
  mkdir -p "$out" || return 1
  resolve_release || return 1
  release="release=${RELEASE_SPEC}"
  for ((r = 1; r <= ${TORCHFITS_SWEEP_REPEATS:-2}; r++)); do
    for who in candidate release both; do
      local subjects=(--subject candidate=installed)
      [[ "$who" == release ]] && subjects=(--subject "$release")
      [[ "$who" == both ]] && subjects+=(--subject "$release")
      echo "${who} repeat=${r} before $(tr '\n' ' ' < /sys/fs/cgroup/cpu.stat 2>/dev/null)" >> "${out}/cpu_stat.log"
      TFH_AB_RUSAGE=1 "$ENV_PY" benchmarks/bench_ab.py --suite standard \
        --case-budget "${TORCHFITS_SWEEP_BUDGET:-8}" --min-rounds 8 \
        ${TORCHFITS_SWEEP_FILTER:+--filter "$TORCHFITS_SWEEP_FILTER"} \
        "${subjects[@]}" --run-id "${who}_r${r}" --output-dir "$out" || rc=1
      echo "${who} repeat=${r} after $(tr '\n' ' ' < /sys/fs/cgroup/cpu.stat 2>/dev/null)" >> "${out}/cpu_stat.log"
    done
  done
  return "$rc"
}

# probe-range: a cold partial read of a large public S3 HDU (pub_read_cold:
# 75 MB of a 224 MB HST file) per range-fetch setting, in fresh processes with
# fresh caches (scripts/probe_range.py), TORCHFITS_SWEEP_REPEATS passes. Runs
# in the remote env (obstore) with the subject installed there.
lane_probe_range() {
  local out="${RUN_DIR}/probe-range"
  mkdir -p "$out" "${SCRATCH}/tfh-tmp" || return 1
  pixi install -e remote > "${LOG_DIR}/probe-range-env.log" 2>&1 || return 1
  pixi run -e remote subject "$WHEEL_SPEC" >> "${LOG_DIR}/probe-range-env.log" 2>&1 || return 1
  TMPDIR="${SCRATCH}/tfh-tmp" pixi run -e remote python scripts/probe_range.py \
    --repeats "${TORCHFITS_SWEEP_REPEATS:-4}" --out "${out}/probe.jsonl"
}

lane_scorecard() {
  if [[ ! -f "$SESSION_FLOOR" ]]; then
    echo "FAIL: no session noise floor at ${SESSION_FLOOR}; run the noise-floor lane first"
    return 1
  fi
  resolve_release || return 1
  "$ENV_PY" scripts/scorecard.py --profile full \
    --release "${RELEASE_SPEC}" \
    --noise-floor "$SESSION_FLOOR" \
    --output-dir "${RUN_DIR}/scorecard" \
    --run-id "scorecard_$(uname -s | tr '[:upper:]' '[:lower:]')_$(uname -m)_${TORCHFITS_HARNESS_RUN_ID}"
}

lane_cfitsio_direct() {
  if [[ ! -f "${TF_DIR}/extern/cfitsio/CMakeLists.txt" ]]; then
    echo "FAIL: ${TF_DIR} has no vendored CFITSIO"
    return 1
  fi
  ensure_cfitsio_build_deps || return 1
  ln -sfn "${TF_DIR}/extern" "${REPO_ROOT}/extern"
  "$ENV_PY" benchmarks/run_cfitsio_direct_bench.py
}

# The remote lane against the endpoints a session reaches with its own
# certificate: VOSpace and /arc -> /scratch staging. It uploads the tier to
# both first (idempotent), then times torchfits against vcp/vos and cp/rsync.
# Its S3 arm reads public open data anonymously (STScI on AWS, the pub_*
# cases, on by default here: TFH_REMOTE_PUBLIC=0 turns them off); a private
# bucket joins only if TFH_REMOTE_S3_BUCKET and its keys are in the session.
# Not in "all": it writes to VOSpace and a shared /arc project.
#   TFH_TIER          ci | full                                  [ci]
#   TFH_REMOTE_FS     shared copy of the tier   [/arc/projects/astroai/tfh-bench]
#   TFH_REMOTE_VOS_BASE  VOSpace copy          [vos:<user of TORCHFITS_VOS_DEST>/tfh-bench]
lane_remote() {
  local tier="${TFH_TIER:-ci}"
  local fs="${TFH_REMOTE_FS:-/arc/projects/astroai/tfh-bench}"
  local vos_user="${TORCHFITS_VOS_DEST#vos:}"
  local vos="${TFH_REMOTE_VOS_BASE:-vos:${vos_user%%/*}/tfh-bench}"
  local run_id="remote_canfar_${tier}_${TORCHFITS_HARNESS_RUN_ID}"
  pixi install -e remote || return 1
  # vcp/vos are PyPI-only; into the remote env, never into $HOME.
  pixi run -e remote pip install --quiet vos || return 1
  TFH_UPLOAD_FS="$fs" \
    pixi run -e remote bash scripts/remote_lane_upload.sh "$tier" || return 1
  # VOSpace is a separate service: when the upload fails, run without the
  # vos_* arms (they report SKIPPED) rather than lose the /arc and S3 arms.
  local vos_tier="${vos}/${tier}"
  if ! TFH_UPLOAD_VOS="$vos" \
      pixi run -e remote bash scripts/remote_lane_upload.sh "$tier"; then
    echo "WARN: VOSpace upload to ${vos} failed; vos_* arms skipped" >&2
    vos_tier=""
  fi
  TFH_REMOTE_PUBLIC="${TFH_REMOTE_PUBLIC:-1}" \
    TFH_TIER="$tier" TFH_RUN_ID="$run_id" TFH_REMOTE_VOS="$vos_tier" \
    TFH_FS_SOURCE="${fs}/${tier}" bash scripts/canfar_remote_lane.sh || return 1
  cp -a "benchmarks_results/${run_id}" "${RUN_DIR}/remote"
}

LANES="${TORCHFITS_LANES:-all}"
if [[ "$LANES" == "all" ]]; then
  LANES="corpus replay contract surface coverage perf examples real-data bench-cpu bench-ml bench-megacam cfitsio-direct"
  if [[ "${TORCHFITS_GPU:-0}" == "1" ]]; then
    LANES="${LANES} bench-gpu"
  fi
fi
LANES="${LANES//,/ }"

echo "=== lanes: ${LANES}"
for lane in $LANES; do
  fn="lane_${lane//-/_}"
  if ! declare -F "$fn" >/dev/null; then
    echo "[FAIL] lane=${lane}: unknown lane"
    RESULTS+=("lane=${lane} status=2 secs=0")
    fail=1
    continue
  fi
  echo "--- lane=${lane} start $(date -u +%H:%M:%S)"
  start=$(date +%s)
  log="${LOG_DIR}/${lane}.log"
  run_with_cap "$LANE_SECS" "$fn" > "$log" 2>&1
  rc=$?
  secs=$(( $(date +%s) - start ))
  if [[ "$rc" -eq 124 ]]; then
    echo "[FAIL] lane=${lane}: exceeded ${LANE_SECS}s"
    fail=1
  elif [[ "$rc" -ne 0 ]]; then
    echo "[FAIL] lane=${lane} (rc=${rc}) after ${secs}s; tail of ${log}"
    tail -25 "$log"
    fail=1
  else
    echo "[ OK ] lane=${lane} ${secs}s"
  fi
  RESULTS+=("lane=${lane} status=${rc} secs=${secs}")
  persist
done

echo "=== summary ==="
printf '%s\n' "${RESULTS[@]}" | tee "${RUN_DIR}/summary.txt"
echo "results: ${VOS_DEST:-${RUN_DIR} (not persisted: TORCHFITS_VOS_DEST unset)}"
if [[ "$fail" -ne 0 ]]; then
  echo "RESULT: FAIL"
  echo "RESULT: FAIL" >> "${RUN_DIR}/summary.txt"
  persist
  exit 1
fi
echo "RESULT: PASS"
echo "RESULT: PASS" >> "${RUN_DIR}/summary.txt"
persist
