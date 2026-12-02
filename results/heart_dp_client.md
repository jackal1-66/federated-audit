Fed-Heart-Disease, client-level DP-FedAvg (delta = 1e-5, all 4 clients every round, so no amplification by sampling), test AUC per site. The server must be trusted. Mean over seeds, 95% bootstrap interval (resampling test samples within each site).

| | cleveland | hungarian | switzerland | va | site-macro | pooled | seeds |
|---|---|---|---|---|---|---|---|
| epsilon inf | 0.855 [0.78, 0.92] | 0.870 [0.79, 0.94] | 0.911 [0.78, 1.00] | 0.719 [0.46, 0.92] | 0.839 [0.75, 0.90] | 0.805 [0.75, 0.86] | 3 |
| epsilon 8 | 0.841 [0.76, 0.90] | 0.848 [0.77, 0.92] | 0.956 [0.87, 1.00] | 0.705 [0.47, 0.89] | 0.837 [0.73, 0.89] | 0.785 [0.73, 0.83] | 3 |
| epsilon 4 | 0.821 [0.74, 0.88] | 0.837 [0.76, 0.90] | 0.911 [0.80, 1.00] | 0.701 [0.47, 0.89] | 0.818 [0.72, 0.87] | 0.767 [0.72, 0.81] | 3 |
| epsilon 2 | 0.788 [0.71, 0.85] | 0.812 [0.74, 0.88] | 0.822 [0.71, 0.93] | 0.630 [0.43, 0.81] | 0.763 [0.68, 0.82] | 0.737 [0.69, 0.78] | 3 |
| epsilon 1 | 0.750 [0.67, 0.81] | 0.783 [0.71, 0.85] | 0.733 [0.62, 0.84] | 0.591 [0.42, 0.75] | 0.714 [0.65, 0.77] | 0.704 [0.66, 0.75] | 3 |
