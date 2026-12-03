Membership inference against the final global model (32 models on random halves of every site, 4 attacked with 31 shadows each; 2,960 attacked samples). Bound: the largest value any attack can reach against (epsilon, delta)-DP training, using the loosest epsilon and delta over sites. The overfitting MLP is a positive control.

| | epsilon | loss AUC | LiRA AUC | LiRA TPR @ 1% FPR | LiRA TPR @ 5% FPR | bound AUC | bound TPR @ 1% | bound TPR @ 5% |
|---|---|---|---|---|---|---|---|---|
| logistic-nodp | inf | 0.515 | 0.512 | 0.013 | 0.048 | 1.000 | 1.000 | 1.000 |
| logistic-sample-eps8 | 8.00 | 0.513 | 0.497 | 0.014 | 0.050 | 1.000 | 1.000 | 1.000 |
| logistic-sample-eps4 | 4.00 | 0.513 | 0.497 | 0.015 | 0.060 | 0.982 | 0.549 | 0.983 |
| logistic-sample-eps2 | 2.00 | 0.513 | 0.499 | 0.015 | 0.061 | 0.882 | 0.078 | 0.373 |
| logistic-sample-eps1 | 1.00 | 0.512 | 0.500 | 0.015 | 0.058 | 0.733 | 0.031 | 0.140 |
| logistic-client-eps8 | 7.99 | 0.516 | 0.484 | 0.012 | 0.044 | 1.000 | 1.000 | 1.000 |
| logistic-client-eps4 | 4.00 | 0.514 | 0.490 | 0.012 | 0.045 | 0.982 | 0.545 | 0.983 |
| logistic-client-eps2 | 2.00 | 0.511 | 0.498 | 0.011 | 0.048 | 0.881 | 0.074 | 0.369 |
| logistic-client-eps1 | 1.00 | 0.509 | 0.502 | 0.011 | 0.049 | 0.731 | 0.027 | 0.136 |
| mlp-nodp | inf | 0.621 | 0.729 | 0.074 | 0.212 | 1.000 | 1.000 | 1.000 |
| mlp-sample-eps8 | 8.00 | 0.533 | 0.507 | 0.017 | 0.058 | 1.000 | 1.000 | 1.000 |
| mlp-sample-eps1 | 1.00 | 0.516 | 0.497 | 0.003 | 0.050 | 0.733 | 0.031 | 0.140 |
