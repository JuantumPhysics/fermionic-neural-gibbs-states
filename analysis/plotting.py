"""Shared data-loading helpers for figure scripts and notebooks."""
import csv
from pathlib import Path

if __package__:
    from .export_energy import read_energy_log, read_energy_run
else:
    from export_energy import read_energy_log, read_energy_run


def read_csv(path):
    """Read a CSV table as a list of dictionaries, preserving row order."""
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))
