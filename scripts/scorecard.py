#!/usr/bin/env python3
"""Performance scorecard: one command, one markdown page.

Runs the interleaved A/B matrix (``benchmarks/bench_ab.py --peers``) for the
torchfits candidate, every available comparator (astropy, fitsio, CFITSIO
direct, and fpack/funpack/fitsverify/imcopy on the cli cases) and, optionally,
earlier torchfits releases, then writes ``scorecard.md`` with:

- per case: torchfits against the fastest comparator, with the ratio, its
  95 % CI (paired by round), the noise floor used and the verdict
  (win / tie-within-noise / loss);
- per comparator: win / tie / loss counts and the geomean ratio;
- earlier releases: the same verdicts, candidate against each release
  (regressions are listed);
- the deficit list: every loss with its cause and accepted reason from
  ``benchmarks/baselines/deficit_causes.json`` (or "cause not measured");
- arms that could not run, and the comparators with no driver here.

Profiles::

    pixi run scorecard                      # quick: gate suite, short budgets
    pixi run scorecard --profile full --release torchfits==1.3.3   # quiet host
    pixi run scorecard --run RUN_DIR        # re-render an existing bench-ab run

The published scorecard lives in this repository, under
docs/assets/bench/<run>/ and summarised in docs/benchmarks.md; torchfits'
docs/performance.md links to it. The quick profile proves the pipeline on a
shared machine, the full profile is the one to publish (run it on a quiet
host).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bench_compare as bc  # noqa: E402

from benchmarks.bench_stats import NoiseFloor, geomean, resolve_floor_arg  # noqa: E402
from benchmarks.comparators import UNAVAILABLE  # noqa: E402
from benchmarks.config import DEFAULT_OUTPUT_DIR  # noqa: E402

CAUSES = ROOT / "benchmarks" / "baselines" / "deficit_causes.json"

PROFILES: dict[str, list[str]] = {
    # Proves the pipeline on a shared machine in a few minutes.
    "quick": [
        "--suite",
        "gate",
        "--case-budget",
        "1.5",
        "--min-rounds",
        "4",
        "--ci-target",
        "0.05",
    ],
    # The publishable run: every case, the adaptive defaults.
    "full": ["--suite", "standard", "--case-budget", "8", "--min-rounds", "8"],
}

CAND = "candidate"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--profile", choices=sorted(PROFILES), default="quick")
    p.add_argument(
        "--candidate",
        default="installed",
        help="torchfits under test: 'installed' (this env), a wheel or a pip spec",
    )
    p.add_argument(
        "--release",
        action="append",
        default=[],
        metavar="SPEC",
        help="An earlier release to compare with, e.g. torchfits==1.3.3 (repeat)",
    )
    p.add_argument("--filter", default="", help="Regex on case_id")
    p.add_argument("--run", type=Path, default=None, help="Render this run, no timing")
    p.add_argument("--run-id", default="")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument(
        "--noise-floor",
        type=Path,
        default=None,
        help="Per-case floor CSV (default: this platform's; 'none' for none)",
    )
    p.add_argument("--floor-scale", type=float, default=1.5)
    p.add_argument("--min-effect", type=float, default=0.05)
    p.add_argument("--min-abs-us", type=float, default=1.0)
    p.add_argument("--markdown", type=Path, default=None, help="Also write here")
    p.add_argument(
        "bench_args",
        nargs=argparse.REMAINDER,
        help="After --: extra bench-ab arguments (override the profile)",
    )
    args = p.parse_args(argv)
    host = run_host(args.run) if args.run else None
    args.noise_floor = resolve_floor_arg(args.noise_floor, host)
    return args


def run_host(run_dir: Path) -> tuple[str, str]:
    """The ``(system, machine)`` a bench-ab run was measured on.

    bench-ab writes it to every row of ``results.csv`` (``host``, e.g.
    ``Linux-x86_64``); a run that mixes hosts cannot be scored.
    """
    hosts = set(bc.load_run(str(run_dir)).rows["host"].dropna().astype(str))
    if len(hosts) != 1:
        raise SystemExit(f"{run_dir}: expected one host in results.csv, got {hosts}")
    system, _, machine = hosts.pop().partition("-")
    return system, machine


def _release_name(spec: str) -> str:
    """``r<version>`` for ``torchfits==X``, a ``torchfits-X-*.whl`` wheel (the
    CANFAR lanes' source build of a release) or ``git+URL@vX``."""
    if "==" in spec:
        return "r" + spec.split("==", 1)[-1]
    name = Path(spec).name
    if name.startswith("torchfits-") and name.endswith(".whl"):
        return "r" + name.split("-")[1]
    if spec.startswith("git+") and "@" in spec:
        return "r" + spec.rsplit("@", 1)[-1].removeprefix("v")
    return "release"


def run_bench(args: argparse.Namespace) -> Path:
    from benchmarks import bench_ab

    run_id = args.run_id or f"scorecard_{args.profile}_{time.strftime('%Y%m%d_%H%M%S')}"
    argv = list(PROFILES[args.profile])
    argv += ["--peers", "--run-id", run_id, "--output-dir", str(args.output_dir)]
    argv += ["--subject", f"{CAND}={args.candidate}"]
    for spec in args.release:
        argv += ["--subject", f"{_release_name(spec)}={spec}"]
    if args.filter:
        argv += ["--filter", args.filter]
    extra = [a for a in args.bench_args if a != "--"]
    rc = bench_ab.main(argv + extra)
    if rc:
        raise SystemExit(f"bench-ab failed ({rc})")
    return args.output_dir / run_id


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


def _floor(args: argparse.Namespace) -> NoiseFloor:
    if args.noise_floor is not None:
        return NoiseFloor.load(
            args.noise_floor, scale=args.floor_scale, minimum=args.min_effect
        )
    return NoiseFloor.empty(scale=args.floor_scale, minimum=args.min_effect)


def _cand_subject(run: bc.Run) -> str:
    subjects = sorted(set(run.rows[run.rows["library"] == "torchfits"]["subject"]))
    return CAND if CAND in subjects else (subjects[0] if subjects else "")


def vs_library(
    run: bc.Run, library: str, floor: NoiseFloor, args: argparse.Namespace
) -> pd.DataFrame:
    cand = bc._arm_table(run, library="torchfits", subject=_cand_subject(run))
    base = run.rows[run.rows["library"] == library]
    cases = set(base["case_id"])
    cand = cand[cand["case_id"].isin(cases)]
    if cand.empty:
        return pd.DataFrame()
    out = bc.compare(
        run,
        run,
        base,
        cand,
        key=bc.PEER_KEY,
        floor=floor,
        paired=True,
        min_abs_s=args.min_abs_us * 1e-6,
    )
    out["vs"] = library
    return out


def vs_release(
    run: bc.Run, release: str, floor: NoiseFloor, args: argparse.Namespace
) -> pd.DataFrame:
    base = bc._arm_table(run, library="torchfits", subject=release)
    cand = bc._arm_table(run, library="torchfits", subject=_cand_subject(run))
    out = bc.compare(
        run,
        run,
        base,
        cand,
        key=bc.CASE_KEY,
        floor=floor,
        paired=True,
        min_abs_s=args.min_abs_us * 1e-6,
    )
    out["vs"] = release
    return out


def per_case(per_lib: pd.DataFrame) -> pd.DataFrame:
    """One row per case: torchfits against its fastest comparator."""
    rows = []
    for case_id, g in per_lib.groupby("case_id", sort=False):
        scored = g[g["verdict"].isin(["win", "tie", "loss"])]
        if scored.empty:
            first = g.iloc[0]
            rows.append({**first.to_dict(), "vs": "-", "verdict": first["verdict"]})
            continue
        best = scored.loc[scored["base_s"].astype(float).idxmin()]
        rows.append(best.to_dict())
    return pd.DataFrame(rows)


def _ms(v: Any) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    v = float(v)
    if v >= 1.0:
        return f"{v:.3g} s"
    return f"{v * 1e3:.3g} ms" if v >= 1e-3 else f"{v * 1e6:.3g} µs"


def _ci(r: Any) -> str:
    lo, hi = r.get("ci_lo"), r.get("ci_hi")
    if lo is None or pd.isna(lo):
        return "n/a"
    return f"{lo:.2f}–{hi:.2f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(c.replace("|", "/") for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _counts(df: pd.DataFrame) -> tuple[int, int, int]:
    vc = df["verdict"].value_counts()
    return int(vc.get("win", 0)), int(vc.get("tie", 0)), int(vc.get("loss", 0))


def load_causes() -> dict[str, dict[str, str]]:
    if not CAUSES.is_file():
        return {}
    data = json.loads(CAUSES.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def render(run_dir: Path, args: argparse.Namespace) -> str:
    run = bc.load_run(str(run_dir))
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    floor = _floor(args)
    labels = dict(
        zip(run.rows["case_id"], run.rows.get("case_label", run.rows["case_id"]))
    )
    libraries = sorted(set(run.rows["library"]) - {"torchfits"})
    per_lib = pd.concat(
        [vs_library(run, lib, floor, args) for lib in libraries], ignore_index=True
    )
    cand = _cand_subject(run)
    releases = sorted(
        set(run.rows[run.rows["library"] == "torchfits"]["subject"]) - {cand}
    )
    causes = load_causes()

    out = ["# torchfits performance scorecard", ""]
    subj = meta.get("subjects", {})
    peers = meta.get("peers", {})
    cv = subj.get(cand, {})
    out.append(
        f"Run `{run.label}` ({meta.get('settings', {}).get('suite', '?')} suite, "
        f"{'profile ' + args.profile if args.run is None else 're-rendered'}), "
        f"{meta.get('started', '?')}, "
        f"{' '.join(run_host(run_dir))}, "
        f"{meta.get('elapsed_s', '?')} s. Candidate: torchfits "
        f"{cv.get('torchfits', '?')} ({cv.get('source', cv.get('spec', '?'))}), "
        f"torch {cv.get('torch', '?')}."
    )
    vers = [
        f"{k} {v}"
        for k, v in peers.items()
        if k in libraries and isinstance(v, str) and not v.startswith("unavailable")
    ]
    if vers:
        out.append("Comparators: " + "; ".join(vers) + ".")
    for r in releases:
        rv = subj.get(r, {})
        out.append(
            f"Release `{r}`: torchfits {rv.get('torchfits', '?')} "
            f"({rv.get('source', rv.get('spec', '?'))})"
            + (", own torch in its venv" if rv.get("torch_installed_in_venv") else "")
            + "."
        )
    floor_desc = (
        f"`{args.noise_floor.relative_to(ROOT) if args.noise_floor.is_relative_to(ROOT) else args.noise_floor}` "
        f"(same-session floors) × {args.floor_scale}, never below {args.min_effect:.0%}"
        if args.noise_floor is not None
        else f"none measured: flat {args.min_effect:.0%}"
    )
    out += [
        "",
        f"Verdicts: ratio = torchfits time / comparator time (below 1: torchfits "
        f"faster), 95 % CI paired by round; **loss** when the ratio exceeds "
        f"1 + floor and the CI lies above 1, **win** when it is below "
        f"1 / (1 + floor) and the CI lies below 1, **tie** otherwise. Noise "
        f"floor: {floor_desc}; cases the floor file has not measured use their "
        f"domain's 90th percentile.",
        "",
    ]

    cases = per_case(per_lib) if not per_lib.empty else pd.DataFrame()
    scored = (
        cases[cases["verdict"].isin(["win", "tie", "loss"])]
        if not cases.empty
        else cases
    )
    w, t, lo = _counts(scored) if not scored.empty else (0, 0, 0)
    out += [
        "## Summary",
        "",
        f"{len(scored)} cases scored against the fastest comparator: "
        f"**{w} win, {t} tie, {lo} loss**"
        + (
            f"; geomean ratio {geomean(scored['ratio'].astype(float)):.3f}"
            if len(scored)
            else ""
        )
        + ".",
        "",
        "## Per comparator",
        "",
    ]
    rows = []
    for lib in libraries:
        g = per_lib[per_lib["vs"] == lib]
        s = g[g["verdict"].isin(["win", "tie", "loss"])]
        if g.empty:
            continue
        cw, ct, cl = _counts(s)
        sk = int((~g["verdict"].isin(["win", "tie", "loss"])).sum())
        gm = f"{geomean(s['ratio'].astype(float)):.3f}" if len(s) else ""
        rows.append([lib, str(len(s)), str(cw), str(ct), str(cl), str(sk), gm])
    out += [
        _table(
            ["comparator", "cases", "win", "tie", "loss", "not run", "geomean ratio"],
            rows,
        ),
        "",
    ]

    out += ["## Per case (torchfits vs the fastest comparator)", ""]
    rows = []
    for _, r in cases.iterrows():
        rows.append(
            [
                str(r["case_id"]),
                str(labels.get(r["case_id"], "")),
                _ms(r.get("cand_s")),
                str(r.get("vs", "")),
                _ms(r.get("base_s")),
                f"{float(r['ratio']):.3f}"
                if not pd.isna(r.get("ratio", float("nan")))
                else "",
                _ci(r),
                f"{float(r['floor']) * 100:.0f}%"
                if not pd.isna(r.get("floor", float("nan")))
                else "",
                f"**{r['verdict']}**" if r["verdict"] == "loss" else str(r["verdict"]),
            ]
        )
    out += [
        _table(
            [
                "case",
                "what",
                "torchfits",
                "fastest comparator",
                "its time",
                "ratio",
                "95% CI",
                "floor",
                "verdict",
            ],
            rows,
        ),
        "",
    ]

    if releases:
        out += ["## Earlier releases", ""]
        rows = []
        regress: list[list[str]] = []
        for rel in releases:
            d = vs_release(run, rel, floor, args)
            s = d[d["verdict"].isin(["win", "tie", "loss"])]
            cw, ct, cl = _counts(s)
            gm = f"{geomean(s['ratio'].astype(float)):.3f}" if len(s) else ""
            rows.append(
                [
                    rel,
                    subj.get(rel, {}).get("torchfits", "?"),
                    str(len(s)),
                    str(cw),
                    str(ct),
                    str(cl),
                    gm,
                ]
            )
            for _, r in d[d["verdict"].isin(["loss", "error"])].iterrows():
                regress.append(
                    [
                        rel,
                        str(r["case_id"]),
                        _ms(r.get("base_s")),
                        _ms(r.get("cand_s")),
                        f"{float(r['ratio']):.3f}"
                        if not pd.isna(r.get("ratio", float("nan")))
                        else "",
                        str(r["verdict"]),
                    ]
                )
        out += [
            "Candidate against each release (win = the candidate is faster).",
            "",
            _table(
                [
                    "release",
                    "version",
                    "cases",
                    "win",
                    "tie",
                    "regression",
                    "geomean ratio",
                ],
                rows,
            ),
            "",
        ]
        if regress:
            out += [
                "Regressions beyond the noise floor:",
                "",
                _table(
                    [
                        "release",
                        "case",
                        "release time",
                        "candidate",
                        "ratio",
                        "verdict",
                    ],
                    regress,
                ),
                "",
            ]
        else:
            out += ["No regression beyond the noise floor.", ""]

    out += ["## Deficits", ""]
    losses = (
        per_lib[per_lib["verdict"] == "loss"].sort_values("ratio", ascending=False)
        if not per_lib.empty
        else per_lib
    )
    if losses.empty:
        out += ["None: torchfits wins or ties every scored case.", ""]
    else:
        rows = []
        for _, r in losses.iterrows():
            c = causes.get(f"{r['case_id']}:{r['vs']}") or causes.get(
                str(r["case_id"]), {}
            )
            rows.append(
                [
                    str(r["case_id"]),
                    str(r["vs"]),
                    f"{float(r['ratio']):.2f}",
                    c.get("cause", "cause not measured yet"),
                    c.get("accepted", "—"),
                ]
            )
        out += [
            "Every case torchfits loses beyond the noise floor, against any "
            "comparator; causes and accepted reasons come from "
            "`benchmarks/baselines/deficit_causes.json`.",
            "",
            _table(["case", "vs", "ratio", "measured cause", "accepted reason"], rows),
            "",
        ]

    notrun = (
        run.rows[run.rows["status"].astype(str) != "OK"]
        if "status" in run.rows
        else run.rows.iloc[0:0]
    )
    if len(notrun):
        out += ["## Arms not run", ""]
        out.append(
            _table(
                ["case", "arm", "status", "reason"],
                [
                    [
                        str(r["case_id"]),
                        str(r["subject"] or r["library"]),
                        str(r["status"]),
                        str(r.get("skip_reason", ""))[:140],
                    ]
                    for _, r in notrun.iterrows()
                ],
            )
        )
        out.append("")
    unavailable = meta.get("comparators_unavailable") or UNAVAILABLE
    out += ["## Comparators with no driver here", ""]
    out.append(_table(["comparator", "why"], [[k, v] for k, v in unavailable.items()]))
    out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_dir = args.run if args.run is not None else run_bench(args)
    if not (run_dir / "results.csv").is_file():
        raise SystemExit(f"no results.csv in {run_dir}")
    report = render(run_dir, args)
    (run_dir / "scorecard.md").write_text(report + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\n[scorecard] wrote {run_dir / 'scorecard.md'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
