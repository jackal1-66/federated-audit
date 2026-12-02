Malicious clients: Fed-Heart-Disease pooled and split into 6 clients (Dirichlet alpha 1.0; attackers client0 with 85 and client1 with 52 of 486 training samples). Sign flip sends -4x and scale sends 10x the honest update. Test AUC of the global model on the pooled test set. Krum uses f = 1; its guarantee does not cover 2 attackers. Trimmed (beta 0.34, 2 per side) equals the median for n = 6. Mean over seeds, 95% bootstrap interval (resampling test samples within each site).

| | fedavg | median | trimmed-k1 | trimmed | krum | multikrum | clip |
|---|---|---|---|---|---|---|---|
| none | 0.805 [0.75, 0.86] | 0.807 [0.75, 0.86] | 0.807 [0.75, 0.86] | 0.807 [0.75, 0.86] | 0.797 [0.74, 0.85] | 0.798 [0.74, 0.85] | 0.805 [0.75, 0.86] |
| labelflip-1 | 0.800 [0.75, 0.85] | 0.807 [0.75, 0.86] | 0.806 [0.75, 0.86] | 0.807 [0.75, 0.86] | 0.793 [0.74, 0.84] | 0.801 [0.75, 0.85] | 0.800 [0.75, 0.85] |
| labelflip-2 | 0.785 [0.73, 0.84] | 0.805 [0.75, 0.85] | 0.786 [0.73, 0.84] | 0.805 [0.75, 0.85] | 0.799 [0.75, 0.85] | 0.803 [0.75, 0.85] | 0.785 [0.73, 0.84] |
| signflip-1 | 0.650 [0.61, 0.69] | 0.802 [0.75, 0.85] | 0.798 [0.75, 0.85] | 0.802 [0.75, 0.85] | 0.793 [0.74, 0.84] | 0.801 [0.75, 0.85] | 0.776 [0.73, 0.82] |
| signflip-2 | 0.298 [0.25, 0.35] | 0.793 [0.74, 0.84] | 0.519 [0.46, 0.58] | 0.793 [0.74, 0.84] | 0.799 [0.75, 0.85] | 0.803 [0.75, 0.85] | 0.731 [0.68, 0.78] |
| scale-1 | 0.804 [0.75, 0.86] | 0.808 [0.75, 0.86] | 0.809 [0.76, 0.86] | 0.808 [0.75, 0.86] | 0.793 [0.74, 0.84] | 0.801 [0.75, 0.85] | 0.807 [0.75, 0.86] |
| scale-2 | 0.799 [0.75, 0.85] | 0.810 [0.76, 0.86] | 0.810 [0.76, 0.86] | 0.810 [0.76, 0.86] | 0.799 [0.75, 0.85] | 0.803 [0.75, 0.85] | 0.808 [0.75, 0.86] |
