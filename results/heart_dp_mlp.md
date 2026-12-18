Utility of the overfitting MLP used as the membership positive control, without DP and with sample-level DP-SGD, natural split, test AUC per site. Mean over seeds, 95% bootstrap interval (resampling test samples within each site). The interval covers test sampling only; the DP noise makes results vary between seeds, shown as the standard deviation of the site-macro value over 20 seeds.

| | cleveland | hungarian | switzerland | va | site-macro | pooled | site-macro sd over seeds | seeds |
|---|---|---|---|---|---|---|---|---|
| epsilon inf | 0.784 [0.69, 0.87] | 0.817 [0.72, 0.91] | 0.713 [0.53, 0.88] | 0.637 [0.40, 0.84] | 0.738 [0.66, 0.82] | 0.746 [0.69, 0.80] | 0.029 | 20 |
| epsilon 8 | 0.704 [0.65, 0.76] | 0.713 [0.66, 0.77] | 0.788 [0.71, 0.85] | 0.661 [0.52, 0.77] | 0.717 [0.65, 0.75] | 0.681 [0.64, 0.72] | 0.071 | 20 |
| epsilon 1 | 0.620 [0.58, 0.66] | 0.653 [0.61, 0.70] | 0.747 [0.69, 0.80] | 0.610 [0.50, 0.70] | 0.658 [0.60, 0.68] | 0.622 [0.60, 0.65] | 0.072 | 20 |
