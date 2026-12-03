"""Time evolution and Welch reconstruction, shared by every operating point."""
import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess

import numpy as np

from .config import choose_nperseg, segment_count
from .theory import kernels

PACKAGE = Path(__file__).resolve().parent


def build_library():
    source = PACKAGE/"step.c"
    tag = hashlib.sha256(source.read_bytes()+platform.machine().encode()+b"O3-ffp-contract-off-v1").hexdigest()[:16]
    suffix = ".dylib" if platform.system() == "Darwin" else ".so"
    target = PACKAGE/".cache"/f"step_{tag}{suffix}"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        compiler = shlex.split(os.environ.get("CC", shutil.which("clang") or shutil.which("cc") or "cc"))
        flags = ["-dynamiclib"] if suffix == ".dylib" else ["-shared", "-fPIC"]
        temporary = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        try:
            subprocess.run([*compiler, "-O3", "-ffp-contract=off", *flags, str(source), "-lm", "-o", str(temporary)], check=True)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return str(target)


@lru_cache(maxsize=1)
def load_step(path):
    fn = ctypes.CDLL(path).gie_step
    pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int64, pointer, pointer, pointer, pointer, pointer]
    fn.restype = None
    return fn


def coefficients(mode, physics, dt):
    return np.array([dt, mode["omega_m"], physics.Gamma, mode["c_theta"], physics.g_fb, physics.omega_fb,
                     np.sqrt(mode["fth"]*dt), np.sqrt(mode["frad"]*dt),
                     np.cos(mode["theta"]), -np.sin(mode["theta"]), *mode["K_forward"]])


def python_step(n, noise, v, state, record, forward):
    """Readable scalar reference for the accelerated update (zero detuning)."""
    h, wm, gamma, c, gf, wf, thermal, ba, ct, st, kq, kp = v
    q, p, j, iprev, qf, pf = state
    for i, (ep, ex, ey) in enumerate(noise):
        fb = -(gf*wf/c)*iprev + (gf*wf*wf/c)*j
        p = p+(-wm*q-gamma*p+fb)*h+thermal*ep-ba*ex
        q = q+wm*p*h
        current = c*q+(-ct*ex+st*ey)/np.sqrt(h)
        j = j+h*(current-wf*j)
        innovation = current-c*qf
        qnext = qf+h*(wm*pf+kq*innovation)
        pf = pf+h*(-wm*qf-gamma*pf+kp*innovation+fb)
        qf, iprev = qnext, current
        record[i] = current
        forward[i] = [qf, pf]
    state[:] = [q, p, j, iprev, qf, pf]


class CovarianceAccumulator:
    """Chan/Welford population covariance with finite-record mean removal."""
    def __init__(self):
        self.count = 0
        self.mean = np.zeros(2)
        self.cross = 0.

    def update(self, values):
        if not len(values):
            return
        average = values.mean(axis=0)
        centered = values-average
        delta = average-self.mean
        total = self.count+len(values)
        self.cross += float(centered[:,0]@centered[:,1])+delta[0]*delta[1]*self.count*len(values)/total
        self.mean += delta*len(values)/total
        self.count = total

    def covariance(self):
        return self.cross/self.count if self.count else np.nan


def seed_for(seed, trial, mode, name, paired=True):
    namespace = 0 if paired else int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    return np.random.SeedSequence([seed, trial, mode, namespace]).generate_state(2, dtype=np.uint64)


def generate_record(mode, physics, case, seed, step):
    ends = [case.samples(t) for t in case.times_s]
    burn = case.samples(case.burn_in_s)
    record = np.empty(ends[-1])
    state = np.zeros(6)
    rng = np.random.default_rng(seed)
    stats = CovarianceAccumulator()
    covariances = {}
    v = coefficients(mode, physics, case.dt)
    start = 0
    for boundary in ends:
        while start < boundary:
            end = min(start+262144, boundary)
            noise = rng.standard_normal((end-start, 3))
            forward = np.empty((end-start, 2))
            step(end-start, noise, v, state, record[start:end], forward)
            stats.update(forward[max(0, burn-start):])
            start = end
        covariances[boundary] = -stats.covariance()
    if not np.all(np.isfinite(state)):
        raise FloatingPointError("Trajectory diverged; check angle, dt, and feedback")
    return record, covariances


def reconstruct_record(record, forward_covariances, mode, physics, case):
    burn = case.samples(case.burn_in_s)
    result = []
    for t in case.times_s:
        end = case.samples(t)
        tail = record[burn:end]
        # Different requested maxima may choose the same actual size at short
        # durations; compute the PSD only once in that case.
        cache = {}
        for maximum in case.welch_max_nperseg:
            size = choose_nperseg(len(tail), case, maximum)
            if size not in cache:
                values, segments = reconstruct_tail(tail, mode, physics, case.dt, size, case.overlap)
                cache[size] = values, segments
            values, segments = cache[size]
            result.append(dict(T_total_s=t, T_tail_s=t-case.burn_in_s,
                               welch_max_nperseg=maximum, nperseg=size, segments=segments,
                               spectral=values, forward_Vqp=forward_covariances[end]))
    return result


def reconstruct_tail(tail, mode, physics, dt, size, overlap):
    count = segment_count(len(tail), size, overlap)
    if not count:
        raise ValueError("Tail is shorter than a Welch segment")
    window = np.hanning(size)
    norm = float(np.mean(window**2))
    psd = np.zeros(size//2+1)
    step = int(size*(1-overlap))
    for start in range(0, len(tail)-size+1, step):
        chunk = tail[start:start+size]
        transformed = np.fft.rfft((chunk-chunk.mean())*window)
        psd += dt/(size*norm)*abs(transformed)**2
    psd /= count
    w = 2*np.pi*np.fft.rfftfreq(size, dt)
    weighted = kernels(w, mode, physics)*psd
    # Exactly reproduce trapezoid integration on sorted two-sided FFT bins:
    # -Nyquist is present, +Nyquist is absent, and both endpoints have half weight.
    value = (2*weighted[:,1:-1].sum(axis=1)+weighted[:,0]+weighted[:,-1]
             -.5*(weighted[:,-1]+weighted[:,-2]))/(size*dt)
    return value, count


def simulate_mode(mode, physics, case, seed, library_path=None):
    step = load_step(library_path) if case.backend == "c" else python_step
    record, covariances = generate_record(mode, physics, case, seed, step)
    return reconstruct_record(record, covariances, mode, physics, case)
