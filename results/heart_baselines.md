Fed-Heart-Disease, test AUC (FLamby settings: logistic regression, Adam). Mean over seeds, 95% bootstrap interval (resampling test samples within each site).

| | cleveland | hungarian | switzerland | va | site-macro | pooled | seeds |
|---|---|---|---|---|---|---|---|
| Local only | 0.840 [0.76, 0.91] | 0.865 [0.79, 0.93] | 0.489 [0.36, 0.60] | 0.621 [0.38, 0.83] | 0.704 [0.64, 0.84] | 0.848 [0.80, 0.89] | 3 |
| Centralised | 0.866 [0.79, 0.93] | 0.875 [0.80, 0.95] | 0.933 [0.80, 1.00] | 0.768 [0.53, 0.95] | 0.861 [0.77, 0.91] | 0.881 [0.84, 0.92] | 3 |
| FedAvg | 0.855 [0.78, 0.92] | 0.872 [0.79, 0.94] | 0.933 [0.80, 1.00] | 0.720 [0.47, 0.92] | 0.845 [0.75, 0.90] | 0.806 [0.75, 0.86] | 3 |
