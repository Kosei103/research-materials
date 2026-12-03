"""Save trial checkpoints and detection tables, and display stationary theory."""
import csv
import json
import math
import os
from pathlib import Path

import numpy as np


def json_safe(value):
    if isinstance(value, dict):
        return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False)+"\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_trials(directory, expected_fingerprint, requested_trials=None):
    trials = {}
    for path in sorted((Path(directory)/"trials").glob("trial_*.json")):
        value = json.loads(path.read_text())
        index = value["run_index"]
        if value["fingerprint"] != expected_fingerprint:
            raise ValueError(f"Cannot mix incompatible trial checkpoint: {path}")
        if type(index) is not int or index < 1 or path.name != f"trial_{index:06d}.json" or index in trials:
            raise ValueError(f"Invalid or duplicate trial checkpoint: {path}")
        if requested_trials is not None and index > requested_trials:
            raise ValueError("Cannot reduce trials below an already saved trial index")
        if not value.get("complete") or not value.get("rows") or any(r["run_index"] != index for r in value["rows"]):
            raise ValueError(f"Incomplete trial checkpoint: {path}")
        trials[index] = value
    return trials


def save_detection_tables(directory, cases):
    trials, rates = [], []
    for name, entry in cases.items():
        requested = entry["settings"]["trials"]
        completed = load_trials(directory/name, entry["fingerprint"], requested)
        groups = {}
        for checkpoint in completed.values():
            for row in checkpoint["rows"]:
                trials.append(row)
                key = (row["T_total_s"], row["welch_max_nperseg"])
                groups.setdefault(key, []).append(row)
        for (time, maximum), rows in sorted(groups.items()):
            count = len(rows)
            detected = sum(row["detected"] for row in rows)
            rates.append(dict(case=name, power_W=rows[0]["power_W"], theta_rad=rows[0]["theta_rad"],
                              T_total_s=time, welch_max_nperseg=maximum, trials=count,
                              requested_trials=requested, physical_count=sum(row["physical"] for row in rows),
                              detected_count=detected, rate_percent=100 * detected / count))
    if trials:
        write_csv(directory/"trials.csv", trials)
        write_csv(directory/"detection_rates.csv", rates)
        print("\nGIE detection rate from spectral covariance estimates")
        for row in rates:
            print(f"{row['case']}  T={row['T_total_s']:g} s  Welch max={row['welch_max_nperseg']}  "
                  f"{row['detected_count']}/{row['trials']} ({row['rate_percent']:.1f}%)")
        print(f"Trial estimates and detection rates: {directory}")


def number(value):
    return "--" if value is None or not np.isfinite(value) else f"{value:.9e}"


def relative_difference(a, b):
    return (b-a)/a if a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and a else None


def theory_rows(report):
    rows = []
    for i,mode in enumerate(("common","difference")):
        for j,component in enumerate(("Vq","Vp","Vqp")):
            a = report["causal_covariance_triplets"][i][j]
            b = report["continuous_spectral_covariance_triplets"][i][j]
            rows.append(dict(scope=mode,quantity=component,causal_theory=a,
                             continuous_spectral_reconstruction=b,
                             relative_difference=relative_difference(a,b)))
        key = mode+"_det"
        a,b = report["causal_metrics"][key],report["continuous_spectral_metrics"][key]
        rows.append(dict(scope=mode,quantity="det_V_mode",causal_theory=a,
                         continuous_spectral_reconstruction=b,relative_difference=relative_difference(a,b)))
    for quantity,key in (("EN","EN_physical"),("Sigma_PT","Sigma"),("det_V","DetV"),("beta","beta")):
        a,b = report["causal_metrics"][key],report["continuous_spectral_metrics"][key]
        rows.append(dict(scope="two_mode",quantity=quantity,causal_theory=a,
                         continuous_spectral_reconstruction=b,
                         relative_difference=relative_difference(a,b)))
    if "witness_definition" in report:
        return rows
    a = report["causal_metrics"]["beta"]
    b = report["continuous_spectral_metrics"]["beta"]
    a,b = (a+1 if a is not None else None),(b+1 if b is not None else None)
    rows.append(dict(scope="two_mode",quantity="SigmaMinusDetV",causal_theory=a,
                     continuous_spectral_reconstruction=b,relative_difference=relative_difference(a,b)))
    return rows


def show_theory(case, physics, seed, report, directory):
    rows = theory_rows(report)
    write_csv(Path(directory)/"theory.csv",rows)
    lines = [f"\n===== Theory before trials: {case.name} =====",
             f"Pin={case.power_W:.12g} W; theta={report['theta_rad']:.12g} rad; seed={seed}",
             f"dt={case.dt:g} s; burn-in={case.burn_in_s:g} s; runs={case.trials}; workers={case.workers}",
             f"Gamma={physics.Gamma:.9e}; Temp={physics.Temp:g} K; g_fb={physics.g_fb:g}; omega_fb/Omega={physics.omega_fb_over_Omega:g}",
             f"T_total={list(case.times_s)} s; Welch maxima={list(case.welch_max_nperseg)}",
             "scope / quantity                 causal theory        theory(int: continuous spectral)"]
    for row in rows:
        lines.append(f"{row['scope']+'/'+row['quantity']:<30} {number(row['causal_theory']):>18}  {number(row['continuous_spectral_reconstruction']):>18}")
    if "witness_definition" in report:
        lines.append(report["witness_definition"])
    else:
        lines.append("SigmaMinusDetV is the entanglement witness; beta is its excess above 1.")
    lines.append(f"Saved theory: {Path(directory)/'theory.csv'}")
    emit(directory,"\n".join(lines))


def emit(directory, text):
    print(text,flush=True)
    with (Path(directory)/"report.txt").open("a") as f:
        f.write(text+"\n")
