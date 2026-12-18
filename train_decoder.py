"""Run the Gaussian decoder trainer from the repository root."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "avatarpointillist"))


if __name__ == "__main__":
    from gstransformer.runners import REGISTRY_RUNNERS

    with REGISTRY_RUNNERS["train.lam"]() as trainer:
        trainer.run()
