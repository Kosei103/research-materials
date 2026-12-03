"""Run the public launcher with its user-edited settings."""
from pathlib import Path

if __name__ == "__main__":
    if (Path(__file__).resolve().parents[1] / "run.py").is_file():
        from run import main
        main()
    else:
        from .core.runner import main
        main(spectral_only=True)
