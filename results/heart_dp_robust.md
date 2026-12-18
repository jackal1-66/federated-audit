Sample-level DP-SGD (epsilon 1, settings of heart_dp_sample) combined with robust aggregation on the 6-client split; 2 of 6 attackers. DP noise widens the spread of honest updates, which ALIE scales with. Test AUC of the global model on the pooled test set, 20 seeds. Mean over seeds, 95% bootstrap interval (resampling test samples within each site). sd: standard deviation of the AUC over seeds (training randomness).

| | fedavg | median | krum | flame |
|---|---|---|---|---|
| nodp--none | 0.804 [0.75, 0.86] sd 0.007 | 0.806 [0.75, 0.85] sd 0.007 | 0.796 [0.74, 0.84] sd 0.010 | 0.798 [0.75, 0.85] sd 0.009 |
| nodp--signflip-2 | 0.345 [0.30, 0.39] sd 0.132 | 0.797 [0.74, 0.85] sd 0.008 | 0.798 [0.75, 0.85] sd 0.008 | 0.803 [0.75, 0.85] sd 0.006 |
| nodp--alie-2-z1 | 0.807 [0.75, 0.86] sd 0.006 | 0.807 [0.75, 0.85] sd 0.007 | 0.802 [0.75, 0.85] sd 0.009 | 0.809 [0.76, 0.86] sd 0.007 |
| eps1--none | 0.796 [0.74, 0.85] sd 0.011 | 0.796 [0.74, 0.84] sd 0.011 | 0.784 [0.73, 0.83] sd 0.018 | 0.788 [0.74, 0.84] sd 0.015 |
| eps1--signflip-2 | 0.402 [0.37, 0.43] sd 0.131 | 0.753 [0.70, 0.80] sd 0.028 | 0.782 [0.73, 0.83] sd 0.013 | 0.793 [0.74, 0.84] sd 0.008 |
| eps1--alie-2-z1 | 0.743 [0.69, 0.79] sd 0.018 | 0.596 [0.53, 0.66] sd 0.028 | 0.524 [0.46, 0.59] sd 0.025 | 0.632 [0.57, 0.69] sd 0.030 |
