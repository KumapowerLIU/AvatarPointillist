"""Batch the release AR exporter over both subject-disjoint training indexes."""
import sys

from data_preparation.pipeline import main

if __name__ == "__main__":
    main(["export-ar", *sys.argv[1:]])
