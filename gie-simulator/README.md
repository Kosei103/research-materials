# GIE simulation

This code simulates homodyne measurements of two gravitationally coupled mirrors. It reconstructs their conditional covariance from the simulated records and computes the GIE detection rate at each measurement time.

## Run

Use Python 3.11 or later and a C compiler such as Clang or GCC on macOS or Linux. From the folder containing this README, create a virtual environment and run one trial.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=2.0"
python run.py --trials 1 --workers 1
```

Set the laser power in watts, homodyne angle in radians, measurement times in seconds, trial count, and worker count in `run.py`. To run several settings together, add another entry with a different name to `CASES`. The same angle applies to both modes. Measurement times include the initial interval discarded for equilibration (100,000 seconds by default).

Run `python run.py --plan` to check the settings and `python run.py` to start the configured trials.

At the top of `run.py`, `SEED = None` draws a fresh seed for each new run. Set `SEED = 12345` to repeat the same noise with the same case names and settings. You can override the file for one run with `python run.py --seed 12345`.
The program prints `seed=...` before the trials. In the run directory, the same integer appears in `manifest.json` under `seed` and in `trials.csv` under `seed_base`. Use `--resume RUN_DIRECTORY` to continue an interrupted run with its saved seed.

By default, different settings use independent noise. For the paired comparisons in the paper, run the settings with `python run.py --paired-noise --seed 2026110752001`. This shares each trial's noise across settings while keeping the two modes independent.

## Results

The program prints the causal and reconstructed theoretical values before running the trials. It then prints the GIE detection rate at each measurement time and the path to the run under `results/`.

- `trials.csv` records each trial's spectral covariance estimates, detection statistic (`beta = Sigma - DetV`), physicality, and detection decision at each time.
- `detection_rates.csv` gives the number of detections, the number of completed trials, and the detection rate in percent for each setting and time.

A detection requires a physical covariance and `1 < beta < 1 + 2*(beta_causal - 1)`, where `beta_causal` is the stationary causal theory value. All completed trials count in the denominator.

The simulator evaluates the theoretical reconstruction with a finite upper frequency cutoff. At the 500 nW GIE-enhancing setting (O500), this gives a differential-mode determinant of 1.2113. The full-frequency integral reported in the paper gives 1.2117. The detection window uses the causal theory value of `beta`.
