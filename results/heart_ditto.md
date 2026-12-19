Ditto personalisation (Li et al. 2021) against FedAvg and local-only training on Fed-Heart-Disease: the natural split and Dirichlet(alpha) label-skew splits into 4 clients. Each client is scored with the model it would use (its personal model under Ditto). Validation could not separate the lambdas (tuning_tune-ditto.md). Site-macro test AUC. Mean over seeds, 95% bootstrap interval (resampling test samples within each site).

| | fedavg | local | ditto0.1 | ditto1 |
|---|---|---|---|---|
| natural | 0.839 [0.75, 0.90] | 0.710 [0.65, 0.84] | 0.792 [0.71, 0.86] | 0.839 [0.75, 0.90] |
| alpha0.1 | 0.932 [0.89, 0.97] | 0.897 [0.85, 0.94] | 0.900 [0.85, 0.94] | 0.921 [0.88, 0.96] |
| alpha0.3 | 0.813 [0.66, 0.92] | 0.809 [0.65, 0.93] | 0.811 [0.66, 0.93] | 0.814 [0.66, 0.92] |
| alpha1 | 0.822 [0.76, 0.88] | 0.810 [0.75, 0.87] | 0.813 [0.75, 0.87] | 0.819 [0.76, 0.88] |
| alpha10 | 0.799 [0.74, 0.85] | 0.800 [0.74, 0.85] | 0.802 [0.74, 0.85] | 0.802 [0.74, 0.85] |
