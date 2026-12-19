Fed-TCGA-BRCA (breast-cancer survival, 6 regions), linear Cox model, concordance index per region. Learning rates chosen on validation data (tuning_tune-lr-tcga.md). Few test events in Europe (2) and Canada (1) make their values close to meaningless; the pooled C-index ranks risk scores of different models for local and Ditto rows. Mean over seeds, 95% bootstrap interval (resampling test samples within each site). The last column is the standard deviation of the site-macro value over the 20 seeds (training randomness).

| | canada | europe | midwest | northeast | south | west | site-macro | pooled | site-macro sd over seeds | seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| local only | 0.750 [0.25, 1.00] | 0.920 [0.79, 1.00] | 0.667 [0.10, 0.99] | 0.776 [0.68, 0.86] | 0.523 [0.26, 0.83] | 0.850 [0.72, 0.95] | 0.748 [0.62, 0.85] | 0.620 [0.51, 0.72] | 0.030 | 20 |
| FedAvg | 1.000 [1.00, 1.00] | 0.890 [0.75, 1.00] | 0.674 [0.00, 0.90] | 0.861 [0.76, 0.94] | 0.733 [0.53, 1.00] | 0.856 [0.61, 0.97] | 0.836 [0.68, 0.91] | 0.850 [0.78, 0.90] | 0.009 | 20 |
| centralised | 1.000 [1.00, 1.00] | 0.985 [0.96, 1.00] | 0.655 [0.00, 0.91] | 0.858 [0.75, 0.94] | 0.628 [0.39, 1.00] | 0.822 [0.52, 0.96] | 0.825 [0.66, 0.90] | 0.846 [0.78, 0.90] | 0.010 | 20 |
| Ditto, lambda 0.1 | 1.000 [1.00, 1.00] | 0.945 [0.87, 1.00] | 0.699 [0.04, 0.97] | 0.852 [0.75, 0.93] | 0.565 [0.33, 0.83] | 0.857 [0.71, 0.94] | 0.820 [0.67, 0.89] | 0.706 [0.60, 0.80] | 0.023 | 20 |
| Ditto, lambda 1 | 1.000 [1.00, 1.00] | 0.935 [0.85, 1.00] | 0.665 [0.02, 0.89] | 0.858 [0.76, 0.93] | 0.600 [0.37, 0.86] | 0.803 [0.58, 0.92] | 0.810 [0.66, 0.88] | 0.712 [0.61, 0.80] | 0.020 | 20 |
