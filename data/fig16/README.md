# Figure 16: dQMC average sign

This folder contains the 65 visible individual dQMC sign estimates selected by the available `plot_bm_paper2.py` Fig. 16 block for the 8×8 Hubbard model at t=1, U=4 and 6.5, target N↑=N↓=26 (hole doping 18.75%, displayed as 18.8%), and Δτ=0.01. Each row is one original run, not an average over runs at the same β. U=4 has 39 rows including repeated-beta runs; U=6.5 has 26. Points beyond β=3 are outside the displayed x range and are not included.

`sign.csv` contains `U,beta,average_sign,sign_std,source`. The sign and error-bar values are the `MEAN_R` and `STD` fields of the first `sgn` measurement row in each dQMC `global_stats.csv`. The reference uses a grand-canonical simulation at a tuned mean density.

`metadata.json` records source paths and SHA-256 hashes for the relevant global statistics and model summaries, and the Fig. 2A directory-selection data. Raw statistics and unrelated observables are not included.

From the release root, using Matplotlib:

```sh
python analysis/plot_fig16.py fig16.pdf
```

The output path must be new. The data are self-contained and do not require Fig. 2A at plotting time.


