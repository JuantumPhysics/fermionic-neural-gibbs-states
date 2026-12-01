#!/usr/bin/env python3
"""Fig. 1 and related 4x4 Hubbard diagnostics: plot packaged clean data.

Run ``python analysis/benchmark_L4_figures.py --list`` from the release root.
For an interactive notebook, open ``notebooks/benchmark_L4_figures.ipynb``.
See the panel directories under data/ for input descriptions.
"""
from figure_workflow import main

if __name__ == '__main__':
    main('l4')
