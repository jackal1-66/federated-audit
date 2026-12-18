Fed-Heart-Disease, client-level DP-FedAvg (delta = 1e-5, all 4 clients every round, so no amplification by sampling), test AUC per site. The server must be trusted. Mean over seeds, 95% bootstrap interval (resampling test samples within each site). The interval covers test sampling only; the DP noise makes results vary between seeds, shown as the standard deviation of the site-macro value over 20 seeds.

| | cleveland | hungarian | switzerland | va | site-macro | pooled | site-macro sd over seeds | seeds |
|---|---|---|---|---|---|---|---|---|
| epsilon inf | 0.849 [0.77, 0.92] | 0.871 [0.79, 0.94] | 0.917 [0.78, 1.00] | 0.724 [0.48, 0.92] | 0.840 [0.75, 0.90] | 0.804 [0.75, 0.85] | 0.012 | 20 |
| epsilon 8 | 0.793 [0.72, 0.85] | 0.819 [0.75, 0.89] | 0.887 [0.76, 0.98] | 0.670 [0.46, 0.83] | 0.792 [0.71, 0.84] | 0.754 [0.71, 0.80] | 0.043 | 20 |
| epsilon 4 | 0.725 [0.67, 0.77] | 0.751 [0.69, 0.81] | 0.807 [0.69, 0.90] | 0.630 [0.48, 0.75] | 0.728 [0.66, 0.77] | 0.696 [0.66, 0.73] | 0.092 | 20 |
| epsilon 2 | 0.633 [0.60, 0.66] | 0.646 [0.61, 0.68] | 0.647 [0.59, 0.70] | 0.573 [0.49, 0.64] | 0.625 [0.59, 0.65] | 0.615 [0.59, 0.64] | 0.138 | 20 |
| epsilon 1 | 0.566 [0.55, 0.58] | 0.571 [0.55, 0.59] | 0.573 [0.54, 0.61] | 0.536 [0.49, 0.58] | 0.562 [0.54, 0.58] | 0.559 [0.55, 0.57] | 0.148 | 20 |
