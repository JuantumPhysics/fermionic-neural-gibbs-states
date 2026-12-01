#!/usr/bin/env python3
"""Ground-state optimization studies, Figs. 3–9 and 11–12.

The figure scripts use a Savitzky–Golay filter.
The Fig. 10 ablation is grouped with the 8x8 Hubbard figures instead. See
``notebooks/optimization_figures.ipynb`` for the interactive workflow.
"""
from figure_workflow import main

if __name__ == '__main__':
    main('optimization')
