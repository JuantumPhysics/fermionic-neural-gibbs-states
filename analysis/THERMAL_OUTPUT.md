# Reading thermal output in Python

The run's `tevo.log` (work) and `tevo_part2.log` (cooling) are native JSON logs. From a notebook or Python script started in the release root, read the energy measurements directly:

```python
from analysis.plotting import read_energy_run, read_energy_log

records = read_energy_run('path/to/run')  # work followed by cooling
cooling = read_energy_log('path/to/run/tevo_part2.log', stage='cooling')

import matplotlib.pyplot as plt
plt.errorbar([p['beta'] for p in cooling], [p['energy'] for p in cooling],
             yerr=[p['sigma'] for p in cooling], fmt='.')
plt.xlabel(r'$\beta$')
plt.ylabel('Energy')
```

Each record has `stage`, `time`, `beta`, `energy`, and `sigma`. The plotted coordinate is `beta = 2 * time`; for work, this coordinate labels the work path and is not an equilibrium inverse temperature. The reader preserves ordering and repeated measurements, including restart boundaries. If the log has no uncertainty, `sigma` is `None`; handle that case before using error bars. The reader checks that the observable and statistic iteration axes agree. It supports both current nested statistic histories and the earlier observable-level iteration layout. `read_energy_run` requires both logs; use `read_energy_log` when only one is available.

CSV is optional: `python analysis/export_energy.py path/to/run/tevo_part2.log energy.csv` exports cooling measurements. `analysis/export_figure_data.py` can export a compatible work-and-cooling table for a supported paper figure, after checking the run's configuration. See `FIG13_ENERGY.md` for diagnostics using the optional energy CSV and packaged reference data.

`analysis.plotting.read_csv(path)` reads packaged CSV tables as dictionaries. The same helpers can be imported in notebooks and scripts.
