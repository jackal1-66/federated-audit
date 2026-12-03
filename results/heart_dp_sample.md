Fed-Heart-Disease, sample-level DP-SGD on every client (delta = 1/(10 n) per site, 400 local steps), test AUC per site. The server need not be trusted. Mean over seeds, 95% bootstrap interval (resampling test samples within each site).

| | cleveland | hungarian | switzerland | va | site-macro | pooled | seeds |
|---|---|---|---|---|---|---|---|
| epsilon inf | 0.855 [0.78, 0.92] | 0.870 [0.79, 0.94] | 0.911 [0.78, 1.00] | 0.719 [0.46, 0.92] | 0.839 [0.75, 0.90] | 0.805 [0.75, 0.86] | 3 |
| epsilon 8 | 0.856 [0.78, 0.92] | 0.870 [0.79, 0.94] | 0.911 [0.78, 1.00] | 0.716 [0.46, 0.92] | 0.838 [0.75, 0.90] | 0.805 [0.75, 0.86] | 3 |
| epsilon 4 | 0.854 [0.78, 0.92] | 0.870 [0.79, 0.94] | 0.911 [0.78, 1.00] | 0.720 [0.46, 0.92] | 0.839 [0.75, 0.90] | 0.805 [0.75, 0.86] | 3 |
| epsilon 2 | 0.852 [0.77, 0.92] | 0.868 [0.79, 0.94] | 0.911 [0.78, 1.00] | 0.719 [0.46, 0.92] | 0.838 [0.75, 0.90] | 0.804 [0.75, 0.86] | 3 |
| epsilon 1 | 0.843 [0.77, 0.91] | 0.867 [0.79, 0.94] | 0.889 [0.72, 1.00] | 0.723 [0.48, 0.92] | 0.831 [0.74, 0.89] | 0.801 [0.75, 0.85] | 3 |
