"""Edit the settings below, then run this file to simulate homodyne measurements."""
from math import pi

from gie.core.runner import main as simulate


SEED = None  # None draws a new seed on each run. Set an integer to reuse the same noise.

# Set the power in watts, the homodyne angle in radians, and the times in seconds.
CASES = [
    {
        "name": "phase",
        "power_W": 60e-9,
        "angle": "fixed",
        "theta_rad": pi / 2,
        "times_s": [500_000, 1_000_000, 2_000_000, 3_000_000],
        "burn_in_s": 100_000,
        "trials": 200,
        "workers": 4,
    },
]


def main():
    settings = {"cases": CASES, "seed": SEED, "paired_noise": False, "output_root": "results"}
    simulate(settings_path=__file__, settings=settings, spectral_only=True)


if __name__ == "__main__":
    main()
