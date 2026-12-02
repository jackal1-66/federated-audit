Client-drift stress test (mechanism check, untuned): Dirichlet alpha 0.1, local SGD lr 0.1, K local steps per round; pooled test accuracy. AUC is unaffected because label skew mainly moves the intercept, which does not change the ranking. Mean over seeds, 95% bootstrap interval (resampling test samples within each site).

| | 1 | 10 | 50 | 200 |
|---|---|---|---|---|
| fedavg | 0.759 [0.71, 0.80] | 0.732 [0.67, 0.78] | 0.731 [0.67, 0.78] | 0.734 [0.67, 0.78] |
| fedprox | 0.759 [0.71, 0.80] | 0.732 [0.67, 0.78] | 0.732 [0.68, 0.78] | 0.731 [0.67, 0.78] |
| fedprox-mu1 | 0.759 [0.71, 0.80] | 0.728 [0.67, 0.78] | 0.731 [0.67, 0.78] | 0.730 [0.67, 0.78] |
| scaffold | 0.759 [0.71, 0.80] | 0.727 [0.67, 0.78] | 0.720 [0.66, 0.77] | 0.722 [0.66, 0.78] |
