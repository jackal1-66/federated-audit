Fed-Heart-Disease natural split, secure aggregation that tolerates clients dropping out: each client drops out with probability p per round after key sharing; rounds with fewer than t = 3 of 4 survivors abort and leave the model unchanged; survivors are averaged with their sample weights. Test AUC per site. Mean over seeds, 95% bootstrap interval (resampling test samples within each site).

| | cleveland | hungarian | switzerland | va | site-macro | pooled | seeds |
|---|---|---|---|---|---|---|---|
| plaintext FedAvg | 0.855 [0.78, 0.92] | 0.870 [0.79, 0.94] | 0.911 [0.78, 1.00] | 0.719 [0.46, 0.92] | 0.839 [0.75, 0.90] | 0.805 [0.75, 0.86] | 3 |
| bonawitz, p = 0 | 0.855 [0.78, 0.92] | 0.870 [0.79, 0.94] | 0.911 [0.78, 1.00] | 0.719 [0.46, 0.92] | 0.839 [0.75, 0.90] | 0.805 [0.75, 0.86] | 3 |
| bonawitz, p = 0.1 | 0.855 [0.78, 0.92] | 0.871 [0.79, 0.94] | 0.911 [0.78, 1.00] | 0.718 [0.46, 0.92] | 0.839 [0.75, 0.90] | 0.805 [0.75, 0.86] | 3 |
| bonawitz, p = 0.2 | 0.853 [0.77, 0.92] | 0.869 [0.79, 0.94] | 0.911 [0.78, 1.00] | 0.716 [0.46, 0.92] | 0.837 [0.75, 0.90] | 0.804 [0.75, 0.86] | 3 |
| bonawitz, p = 0.3 | 0.848 [0.77, 0.92] | 0.864 [0.78, 0.93] | 0.911 [0.78, 1.00] | 0.715 [0.46, 0.92] | 0.835 [0.74, 0.89] | 0.800 [0.74, 0.85] | 3 |
| threshold-ckks, p = 0 | 0.855 [0.78, 0.92] | 0.870 [0.79, 0.94] | 0.911 [0.78, 1.00] | 0.719 [0.46, 0.92] | 0.839 [0.75, 0.90] | 0.805 [0.75, 0.86] | 3 |
| threshold-ckks, p = 0.2 | 0.853 [0.77, 0.92] | 0.869 [0.79, 0.94] | 0.911 [0.78, 1.00] | 0.716 [0.46, 0.92] | 0.837 [0.75, 0.90] | 0.804 [0.75, 0.86] | 3 |
