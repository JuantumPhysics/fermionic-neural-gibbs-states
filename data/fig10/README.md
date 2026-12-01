# Figure 10: integrated inner losses for edge ablation

This folder contains the loss and step-size values for Fig. 10. The two 8×8, N↑=N↓=26, U=6.5 runs are `...3645165`, labeled “BiViT”, and `...3719146`, labeled “No edge embedding”. The plot combines the work-operator and cooling stages and overlays two Taylor-root operator series per run. It does **not** add those two series together.

**Integration convention:** the horizontal axis uses β=2t, while the cumulative quantity sums the logged inner loss multiplied by the logged step size dt in t. Work-stage points are included.

The run configurations and source identifiers are recorded in `metadata.json`.

`inner_losses.csv` contains `model,stage,operator,beta,inner_loss,dt_tau`: 20 work-stage and 130 cooling-stage points for each operator and model, 600 rows in total, through β=1.5. The operator labels 0 and 1 denote the separately accumulated factors. The step widths and losses are the inputs to the cumulative plot. The cumulative sum carries the last work-stage value into the cooling stage independently for each operator.

`metadata.json` records paths and hashes of the original configs, two stage logs and plotting script, and selected configuration fields, including whether the edge field is absent. No original logs or unrelated observables are copied.

From the release root, with NumPy and Matplotlib:

```sh
python analysis/plot_fig10.py fig10.pdf
python analysis/plot_fig10.py --export-data /tmp/fig10-integrated.csv
```

The optional CSV contains both extracted loss/step inputs and the cumulative result. Output paths must be new.


