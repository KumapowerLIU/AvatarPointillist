"""Run the checked subject-level merge from the repository root."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_preparation.pipeline import main

if __name__ == "__main__":
    main(["combine", *sys.argv[1:]])
