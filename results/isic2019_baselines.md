Fed-ISIC2019, test balanced accuracy (FLamby settings: EfficientNet-B0, focal loss, Adam). Mean over seeds, 95% bootstrap interval (resampling test samples within each site).

| | bcn | msk | rosendahl | vidir_modern | vidir_molemax | vienna_dias | site-macro | pooled | seeds |
|---|---|---|---|---|---|---|---|---|---|
| Local only | 0.669 [0.64, 0.69] | 0.672 [0.61, 0.73] | 0.707 [0.66, 0.75] | 0.775 [0.73, 0.83] | 0.765 [0.73, 0.79] | 0.406 [0.29, 0.70] | 0.666 [0.64, 0.72] | 0.722 [0.70, 0.74] | 3 |
| Centralised | 0.730 [0.71, 0.75] | 0.657 [0.60, 0.71] | 0.649 [0.60, 0.69] | 0.757 [0.73, 0.80] | 0.739 [0.65, 0.84] | 0.700 [0.51, 0.80] | 0.705 [0.67, 0.73] | 0.744 [0.73, 0.76] | 3 |
| FedAvg | 0.672 [0.65, 0.69] | 0.441 [0.40, 0.49] | 0.555 [0.50, 0.60] | 0.628 [0.59, 0.77] | 0.739 [0.65, 0.89] | 0.745 [0.56, 0.84] | 0.630 [0.59, 0.67] | 0.650 [0.63, 0.67] | 3 |
