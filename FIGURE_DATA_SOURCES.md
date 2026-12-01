# Figure configurations and data

The trajectory names below identify the runs used by the figure scripts. The corresponding configuration files are in `configs/figure_runs/`. Fig. 13 plots the Fig. 1C data as z-score, energy difference per site and relative excitation-energy bias.

| Figure | Selected original experiment IDs |
| --- | --- |
| 1A | `tf_L4x4_N8_V0.0x1.0_s0_g-1758215488`, `tf_L4x4_N8_V0.0x1.0_s0_g-1758277540`, `tf_L4x4_N8_V0.0x1.0_s0_368029` |
| 1B | `tf_L4x4_N7_V0.0x6.5_s0_406171` |
| 1C, 13 | `tf_L4x4_N7x7_V0.0x1.0_s1_g-1757091082`, `tf_L4x4_N7x7_V0.0x2.0_s1_g-1757265019`, `tf_L4x4_N7x7_V0.0x4.0_s1_g-1757091072` |
| 2A | `tf_L8x8_N26x26_V0.0x2.0_s1_1673613`, `tf_L8x8_N28x28_V0.0x2.0_s1_1673624`, `tf_L8x8_N26x26_V0.0x4.0_s1_1709788`, `tf_L8x8_N26x26_V0.0x6.5_s1_1786030` |

The three 1C configurations have width 16, two heads, 1024 samples/chains, importance sampling enabled, 150 thermal iterations, and β final 8. The 2A files have width 24, 1024 samples/chains and importance sampling disabled; the two U=2 cases have four heads and the U=4 and 6.5 cases six. They use 125 thermal iterations and β final 8.

Pass `seed=` to record and control the random streams of a run. The figure tables contain the values used for plotting. Each `data/fig*/README.md` and its metadata identify the inputs and transformations.
