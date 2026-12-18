Membership inference (as above) against the overfitting MLP trained with CKKS-encrypted aggregation: encryption hides individual updates from the server, not what the final model reveals.

| | epsilon | loss AUC | LiRA AUC | LiRA TPR @ 1% FPR | LiRA TPR @ 5% FPR | bound AUC | bound TPR @ 1% | bound TPR @ 5% |
|---|---|---|---|---|---|---|---|---|
| mlp-nodp (plaintext) | inf | 0.623 | 0.734 | 0.080 | 0.219 | 1.000 | 1.000 | 1.000 |
| mlp-ckks | inf | 0.622 | 0.730 | 0.073 | 0.214 | 1.000 | 1.000 | 1.000 |
| mlp-ckks-sample-eps8 | 8.00 | 0.533 | 0.507 | 0.017 | 0.058 | 1.000 | 1.000 | 1.000 |
