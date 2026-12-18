Proven epsilon next to the epsilon the LiRA attack demonstrates (Jagielski et al. 2020): threshold chosen on half of the 2,960 attacked samples, bound computed on the other half with one-sided 95% Clopper-Pearson intervals. Heuristic, not a rigorous audit: samples of one model are not independent trials. The membership experiments behind it are those of heart_membership.

| | proven epsilon | delta | LiRA AUC | demonstrated epsilon (heuristic lower bound) | TPR lower | FPR upper |
|---|---|---|---|---|---|---|
| logistic-nodp | inf | - | 0.512 | 0.00 | - | - |
| logistic-sample-eps8 | 8.00 | 3.8e-03 | 0.497 | 0.00 | - | - |
| logistic-sample-eps4 | 4.00 | 3.8e-03 | 0.497 | 0.00 | - | - |
| logistic-sample-eps2 | 2.00 | 3.8e-03 | 0.499 | 0.00 | - | - |
| logistic-sample-eps1 | 1.00 | 3.8e-03 | 0.500 | 0.00 | - | - |
| logistic-client-eps8 | 7.99 | 1.0e-05 | 0.484 | 0.00 | - | - |
| logistic-client-eps4 | 4.00 | 1.0e-05 | 0.490 | 0.00 | - | - |
| logistic-client-eps2 | 2.00 | 1.0e-05 | 0.498 | 0.00 | - | - |
| logistic-client-eps1 | 1.00 | 1.0e-05 | 0.502 | 0.00 | - | - |
| mlp-nodp | inf | - | 0.734 | 2.07 | 0.994 | 0.949 |
| mlp-sample-eps8 | 8.00 | 3.8e-03 | 0.507 | 0.00 | - | - |
| mlp-sample-eps1 | 1.00 | 3.8e-03 | 0.497 | 0.00 | - | - |
| mlp-ckks | inf | - | 0.730 | 2.04 | 0.994 | 0.950 |
| mlp-ckks-sample-eps8 | 8.00 | 3.8e-03 | 0.507 | 0.00 | - | - |
