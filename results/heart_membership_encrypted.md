Membership inference (as above) against the overfitting MLP trained with CKKS-encrypted aggregation: encryption hides individual updates from the server, not what the final model reveals.

| | epsilon | loss AUC | LiRA AUC | LiRA TPR @ 1% FPR | LiRA TPR @ 5% FPR | bound AUC | bound TPR @ 1% | bound TPR @ 5% |
|---|---|---|---|---|---|---|---|---|
| mlp-nodp (plaintext) | inf | 0.621 | 0.729 | 0.074 | 0.212 | 1.000 | 1.000 | 1.000 |
| mlp-ckks | inf | 0.623 | 0.733 | 0.076 | 0.215 | 1.000 | 1.000 | 1.000 |
| mlp-ckks-sample-eps8 | 8.00 | 0.533 | 0.507 | 0.017 | 0.058 | 1.000 | 1.000 | 1.000 |
