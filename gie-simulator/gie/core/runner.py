"""Run configured operating points; --plan is deterministic and launches no trials."""
import os
from pathlib import Path
import sys

# A worker is already one compute process; avoid nested BLAS thread pools.
for _variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent/".cache/matplotlib"))

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
import multiprocessing as mp
import platform
import secrets
import shutil
import socket
import time
from zoneinfo import ZoneInfo

import numpy as np

# Support package execution and direct execution of this shared dispatcher.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gie.core.config import DEFAULT_CONFIG, choose_nperseg, fingerprint, load, segment_count
from gie.core.engine import PACKAGE, build_library, seed_for, simulate_mode
from gie.core.output import atomic_json, load_trials, save_detection_tables, show_theory, write_csv
from gie.core.theory import causal_triplet, continuous_reconstruction, covariance_metrics, metrics


def code_sources():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(PACKAGE.iterdir()) if p.suffix in (".py", ".c")}


def source_digest(sources):
    return hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()


def output_name(experiment, stamp):
    """Readable single-point names; keep multi-point batch paths bounded."""
    if len(experiment.cases) == 1:
        case = experiment.cases[0]
        return f"{case.name}-Pin{case.power_W:.12g}W-{stamp}"
    return f"batch-{len(experiment.cases)}points-{stamp}"


def plan(experiment, *, spectral_only=False):
    print("No trajectories generated. Zero detuning; common homodyne angle for both modes.")
    print("Physicality: each mode positive variances, det>=1; V+iJ>=0.")
    if spectral_only:
        print("Spectral covariance reconstruction. Detection requires physicality and 1 < beta < 1 + 2*(beta_causal - 1).")
        print("All completed trials enter the detection rate. Results: trials.csv and detection_rates.csv.")
    else:
        print("Estimates: tail and tail-forward. Intermediate one-sided check: physical and Sigma_PT-det(V)-1>1e-10.")
        print("Saved: covariance estimates, counts, theory, settings/seeds, plots.")
    seed_label = experiment.seed if experiment.seed is not None else "random at execution (saved and reused on resume)"
    print(f"Seed: {seed_label}; paired noise: {experiment.paired_noise}; output: {experiment.output_root}")
    for case in experiment.cases:
        modes = case.modes(experiment.physics)
        values = [causal_triplet(p) for p in modes]
        result = metrics(values,modes,experiment.physics)
        print(f"\n{case.name}: Pin={case.power_W:.9g} W, angle={case.angle}, theta={modes[0]['theta']:.12g} rad")
        print(f"  causal EN={result['EN_physical']:.9g}; trials={case.trials}; workers={case.workers}; backend={case.backend}")
        print(f"  dt={case.dt:g} s; burn-in={case.burn_in_s:g} s; linked-prefix times={list(case.times_s)}")
        memory = case.samples(max(case.times_s))*8*min(case.workers,case.trials)/1e9
        print(f"  Measurement-record arrays alone: ~{memory:.2f} GB across workers (FFT/noise buffers are additional)")
        for t in case.times_s:
            samples = case.samples(t)-case.samples(case.burn_in_s)
            sizes = [choose_nperseg(samples,case,m) for m in case.welch_max_nperseg]
            print(f"  T={t:g}: actual nperseg={sizes}; segments={[segment_count(samples,n,case.overlap) for n in sizes]}")


def theory_report(case, physics, *, spectral_only=False):
    modes = case.modes(physics)
    causal = [causal_triplet(p) for p in modes]
    continuous = [continuous_reconstruction(p,physics,case.dt) for p in modes]
    evaluate = covariance_metrics if spectral_only else metrics
    report = dict(power_W=case.power_W, angle=case.angle, theta_rad=modes[0]["theta"],
                normalizations="vacuum quadrature variance=1; logarithmic negativity in bits",
                modes=modes, causal_covariance_triplets=causal,
                causal_metrics=evaluate(causal,modes,physics),
                continuous_spectral_covariance_triplets=continuous,
                continuous_spectral_metrics=evaluate(continuous,modes,physics))
    if spectral_only:
        report["witness_definition"] = "beta = Sigma - DetV"
        if not np.isfinite(report["causal_metrics"]["beta"]):
            raise ValueError(f"{case.name}: the causal witness must be finite")
    else:
        report["note"] = "Continuous spectral reconstruction uses spectral Vqp. It is not the finite-Welch tail-forward expectation."
    return report


def trial_job(case, physics, seed, paired, index, directory, signature, library, beta_causal=None):
    started = time.perf_counter()
    modes = case.modes(physics)
    parts, seeds = [], []
    for mode_index,mode in enumerate(modes):
        generated = seed_for(seed,index-1,mode_index,case.name,paired)
        seeds.append(generated.tolist())
        parts.append(simulate_mode(mode,physics,case,generated,library))
    rows = []
    methods = ("tail_forward", "tail") if beta_causal is None else ("tail",)
    evaluate = metrics if beta_causal is None else covariance_metrics
    for plus,minus in zip(*parts):
        if (plus["T_total_s"],plus["welch_max_nperseg"]) != (minus["T_total_s"],minus["welch_max_nperseg"]):
            raise ValueError("Normal-mode schedules disagree")
        for method in methods:
            values = np.array([plus["spectral"],minus["spectral"]])
            if method == "tail_forward":
                values[:,2] = [plus["forward_Vqp"],minus["forward_Vqp"]]
            row = dict(case=case.name, power_W=case.power_W, theta_rad=modes[0]["theta"], run_index=index,
                       seed_base=seed,common_seed_0=seeds[0][0],common_seed_1=seeds[0][1],
                       difference_seed_0=seeds[1][0],difference_seed_1=seeds[1][1],
                       T_total_s=plus["T_total_s"], T_tail_s=plus["T_tail_s"], dt=case.dt, method=method,
                       welch_max_nperseg=plus["welch_max_nperseg"], nperseg=plus["nperseg"],segments=plus["segments"],
                       **evaluate(values,modes,physics))
            for m,label in enumerate(("common", "difference")):
                for j,component in enumerate(("Vq", "Vp", "Vqp")):
                    row[f"{label}_{component}"] = float(values[m,j])
            if beta_causal is None:
                row["SigmaMinusDetV"] = row["beta"]+1
            else:
                row["beta_causal"] = beta_causal
                row["detected"] = bool(row["physical"] and 0 < row["beta"] - 1 < 2 * (beta_causal - 1))
            rows.append(row)
    atomic_json(Path(directory)/"trials"/f"trial_{index:06d}.json",
                dict(complete=True,fingerprint=signature,run_index=index,seeds=seeds,
                     elapsed_s=time.perf_counter()-started,rows=rows))
    return index


@contextmanager
def experiment_lock(directory):
    path = directory/".run.lock"
    if path.exists():
        owner = json.loads(path.read_text())
        if owner.get("hostname") != socket.gethostname():
            raise RuntimeError(f"Run lock belongs to another host: {path}")
        try:
            os.kill(owner["pid"],0)
        except ProcessLookupError:
            path.unlink()
        else:
            raise RuntimeError(f"Another launcher is running (PID {owner['pid']})")
    with path.open("x") as f:
        json.dump(dict(pid=os.getpid(),hostname=socket.gethostname()),f)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def run_case(experiment, case, directory, signature, library, on_progress=None, *, spectral_only=False):
    if not spectral_only:
        from gie.core.display import show_results
        from gie.core.results import plot_summary, rebuild_case
    saved = load_trials(directory,signature,case.trials)
    pending = [i for i in range(1,case.trials+1) if i not in saved]
    print(f"\n{case.name}: {len(saved)}/{case.trials} saved; workers={case.workers}",flush=True)
    if not (directory/"theory.json").exists():
        report = theory_report(case, experiment.physics, spectral_only=spectral_only)
        atomic_json(directory/"theory.json", report)
    report = json.loads((directory/"theory.json").read_text())
    show_theory(case,experiment.physics,experiment.seed,report,directory)
    arguments = (case,experiment.physics,experiment.seed,experiment.paired_noise)
    options = {"beta_causal": report["causal_metrics"]["beta"]} if spectral_only else {}
    started = time.perf_counter()
    count = len(saved)
    try:
        if case.workers == 1:
            for index in pending:
                trial_job(*arguments,index,str(directory),signature,library,**options)
                count += 1
                if not spectral_only:
                    rebuild_case(directory,signature,case.trials)
                print(f"  {case.name}: {count}/{case.trials}; elapsed {time.perf_counter()-started:.1f}s",flush=True)
                if on_progress:
                    on_progress()
        elif pending:
            executor = ProcessPoolExecutor(max_workers=case.workers,mp_context=mp.get_context("spawn"))
            try:
                futures = [executor.submit(trial_job,*arguments,index,str(directory),signature,library,**options) for index in pending]
                for future in as_completed(futures):
                    future.result()
                    count += 1
                    if not spectral_only:
                        rebuild_case(directory,signature,case.trials)
                    print(f"  {case.name}: {count}/{case.trials}; elapsed {time.perf_counter()-started:.1f}s",flush=True)
                    if on_progress:
                        on_progress()
            finally:
                executor.shutdown(wait=True,cancel_futures=True)
    finally:
        if not spectral_only:
            completed,summary = rebuild_case(directory,signature,case.trials)
            show_results(directory,completed,summary,report,case.trials)
            plot_summary(summary,directory)
    return None if spectral_only else summary


def resolve_seed(experiment, saved_manifest=None):
    """Choose entropy once in the parent; never draw fresh seeds in workers."""
    if saved_manifest is not None:
        seed = saved_manifest["seed"]
        if experiment.seed is not None and experiment.seed != seed:
            raise ValueError("The requested seed differs from the saved seed")
        if experiment.paired_noise != saved_manifest["paired_noise"]:
            raise ValueError("The requested noise pairing differs from the saved run")
    elif experiment.seed is not None:
        return experiment
    else:
        seed = secrets.randbits(128)
    if type(seed) is not int or seed < 0:
        raise ValueError("Saved seed must be a nonnegative integer")
    return replace(experiment, seed=seed)


def execute(experiment, resume=None, theory_only=False, *, spectral_only=False):
    requested_seed = experiment.seed
    sources = code_sources()
    digest = source_digest(sources)
    if resume:
        directory = Path(resume).resolve()
        if not (directory/"manifest.json").is_file():
            raise ValueError("--resume requires an existing experiment directory with manifest.json")
    else:
        stamp = datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y%m%d_%H%M%S_%f")
        directory = experiment.output_root/output_name(experiment,stamp)
        directory.mkdir(parents=True,exist_ok=False)
    with experiment_lock(directory):
        if resume:
            manifest = json.loads((directory/"manifest.json").read_text())
            if manifest["source_digest"] != digest:
                raise ValueError("Source changed: start a new experiment instead of mixing code versions")
            if manifest.get("spectral_only", False) != spectral_only:
                raise ValueError("Resume with the same reconstruction and detection criterion as the saved run")
            experiment = resolve_seed(experiment, manifest)
        else:
            experiment = resolve_seed(experiment)
            snapshot = directory/"source_snapshot"/"gie"/"core"
            snapshot.mkdir(parents=True)
            for name in sources:
                shutil.copy2(PACKAGE/name,snapshot/name)
            for name in ("__init__.py", "__main__.py"):
                shutil.copy2(PACKAGE.parent/name,snapshot.parent/name)
            # Preserve the actual editable input file, whether Python or TOML.
            input_name = "input_settings"+experiment.config_path.suffix
            shutil.copy2(experiment.config_path,directory/input_name)
            if experiment.config_path.suffix == ".py":
                settings_dir = snapshot.parent
                if experiment.config_path.parent == PACKAGE.parents[1]:
                    # The standalone launcher lives beside gie/.
                    settings_dir = snapshot.parents[1]
                shutil.copy2(experiment.config_path, settings_dir/experiment.config_path.name)
            else:
                configs = snapshot.parent/"configs"
                configs.mkdir()
                shutil.copy2(experiment.config_path,configs/"three_points.toml")
            manifest = dict(created_JST=datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
                            source_digest=digest, source_sha256=sources, seed=experiment.seed,
                            seed_mode="random" if requested_seed is None else "fixed",
                            settings_file=input_name,
                            settings_source=str(experiment.config_path),
                            settings_sha256=hashlib.sha256(experiment.config_path.read_bytes()).hexdigest(),
                            paired_noise=experiment.paired_noise, physics=asdict(experiment.physics),
                            environment=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()),
                            cases={}, linked_prefixes=True, spectral_only=spectral_only)
        # Validate every selected case before launching even the first case.
        for case in experiment.cases:
            signature = fingerprint(experiment,case,digest)
            old = manifest["cases"].get(case.name)
            if old and old["fingerprint"] != signature:
                raise ValueError(f"{case.name}: settings changed; use a new experiment")
            point = directory/case.name
            load_trials(point,signature,case.trials)
            point.mkdir(exist_ok=True)
            manifest["cases"][case.name] = dict(fingerprint=signature,settings=asdict(case),status="pending")
            atomic_json(point/"parameters.json",dict(case=asdict(case),physics=asdict(experiment.physics),
                        actual_theta_rad=case.modes(experiment.physics)[0]["theta"],seed=experiment.seed,
                        paired_noise=experiment.paired_noise,fingerprint=signature))
        manifest["status"] = "running"
        atomic_json(directory/"manifest.json",manifest)
        print(f"Output / resume directory: {directory}",flush=True)
        try:
            library = build_library() if not theory_only and any(c.backend=="c" for c in experiment.cases) else None
            for case in experiment.cases:
                point = directory/case.name
                signature = manifest["cases"][case.name]["fingerprint"]
                manifest["cases"][case.name]["status"] = "running"
                atomic_json(directory/"manifest.json",manifest)
                if theory_only:
                    report = theory_report(case, experiment.physics, spectral_only=spectral_only)
                    atomic_json(point/"theory.json",report)
                    show_theory(case,experiment.physics,experiment.seed,report,point)
                    manifest["cases"][case.name]["status"] = "theory_only"
                else:
                    run_case(experiment,case,point,signature,library,spectral_only=spectral_only)
                    manifest["cases"][case.name]["status"] = "complete"
                atomic_json(directory/"manifest.json",manifest)
            manifest["status"] = ("theory_only" if theory_only else
                                  "complete" if all(c["status"]=="complete" for c in manifest["cases"].values()) else "partial")
        except KeyboardInterrupt:
            manifest["status"] = "interrupted"
            print("Interrupted. Completed trial checkpoints are preserved; use --resume.",flush=True)
            raise
        except Exception:
            manifest["status"] = "failed"
            raise
        finally:
            atomic_json(directory/"manifest.json",manifest)
            # Includes previously completed cases even for a selected-case resume.
            if spectral_only:
                save_detection_tables(directory, manifest["cases"])
            else:
                from gie.core.results import plot_summary, rebuild_case
                combined = []
                for name,entry in manifest["cases"].items():
                    _,summary = rebuild_case(directory/name,entry["fingerprint"],entry["settings"]["trials"])
                    combined.extend(summary)
                write_csv(directory/"comparison.csv",combined)
                plot_summary(combined,directory)
    return directory


def main(argv=None, *, settings_path=None, settings=None, spectral_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    default_name = Path(settings_path).name if settings_path else f"settings.toml if present, otherwise {DEFAULT_CONFIG.name}"
    parser.add_argument("--config",type=Path,
                        help=f"Override the default settings ({default_name}) with a TOML file")
    parser.add_argument("--case",action="append",help="Select named cases; repeat to select several")
    parser.add_argument("--workers",type=int,help="Override workers for selected cases")
    parser.add_argument("--trials",type=int,help="Override trials for selected cases")
    parser.add_argument("--seed",type=int,help="Use a fixed base seed for this run")
    parser.add_argument("--paired-noise", action=argparse.BooleanOptionalAction, default=None,
                        help="Share the input noise across cases at each trial and mode")
    parser.add_argument("--resume",type=Path,help="Resume an existing experiment directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan",action="store_true",help="Print parameters and theory only; no output or random trials")
    group.add_argument("--theory-only",action="store_true",help="Save deterministic theory; no random trials")
    args = parser.parse_args(argv)
    try:
        if args.resume and args.paired_noise is None:
            saved = args.resume / "manifest.json"
            if saved.is_file():
                args.paired_noise = json.loads(saved.read_text())["paired_noise"]
        experiment = load(args.config or settings_path, args.case, args.workers, args.trials,
                          seed=args.seed, paired_noise=args.paired_noise,
                          settings=settings if args.config is None else None)
        if args.plan:
            plan(experiment, spectral_only=spectral_only)
        else:
            if not spectral_only:
                import matplotlib
            directory = execute(experiment,args.resume,args.theory_only,spectral_only=spectral_only)
            if not args.theory_only:
                return directory
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ValueError,RuntimeError,FileNotFoundError) as error:
        parser.exit(2,f"Error: {error}\n")


if __name__ == "__main__":
    main()
