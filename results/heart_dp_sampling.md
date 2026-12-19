Fed-Heart-Disease, client-level DP-FedAvg with Poisson client sampling: each hospital takes part in each round with probability q; the noisy sum is divided by the expected number of participants q N. q = 1 rows are heart_dp_client. With q = 0.5 the noise multiplier roughly halves but so does the divisor, so the noise on the averaged update is about the same; 80 rounds give each hospital the expected participation of 40 rounds at q = 1. Mean over seeds, 95% bootstrap interval (resampling test samples within each site). The interval covers test sampling only; the DP noise makes results vary between seeds, shown as the standard deviation of the site-macro value over 20 seeds.

| | cleveland | hungarian | switzerland | va | site-macro | pooled | site-macro sd over seeds | seeds |
|---|---|---|---|---|---|---|---|---|
| q = 1, 40 rounds, epsilon inf | 0.849 [0.77, 0.92] | 0.871 [0.79, 0.94] | 0.917 [0.78, 1.00] | 0.724 [0.48, 0.92] | 0.840 [0.75, 0.90] | 0.804 [0.75, 0.85] | 0.012 | 20 |
| q = 0.5, 40 rounds, epsilon inf | 0.845 [0.77, 0.91] | 0.868 [0.79, 0.94] | 0.917 [0.78, 1.00] | 0.721 [0.48, 0.92] | 0.838 [0.75, 0.89] | 0.801 [0.75, 0.85] | 0.013 | 20 |
| q = 0.5, 80 rounds, epsilon inf | 0.850 [0.77, 0.92] | 0.871 [0.79, 0.94] | 0.933 [0.80, 1.00] | 0.731 [0.49, 0.93] | 0.846 [0.75, 0.90] | 0.804 [0.75, 0.86] | 0.003 | 20 |
| q = 1, 40 rounds, epsilon 8 | 0.793 [0.72, 0.85] | 0.819 [0.75, 0.89] | 0.887 [0.76, 0.98] | 0.670 [0.46, 0.83] | 0.792 [0.71, 0.84] | 0.754 [0.71, 0.80] | 0.043 | 20 |
| q = 0.5, 40 rounds, epsilon 8 | 0.793 [0.72, 0.85] | 0.819 [0.75, 0.88] | 0.883 [0.75, 0.97] | 0.673 [0.47, 0.84] | 0.792 [0.71, 0.84] | 0.754 [0.71, 0.80] | 0.039 | 20 |
| q = 0.5, 80 rounds, epsilon 8 | 0.791 [0.72, 0.85] | 0.811 [0.74, 0.88] | 0.873 [0.75, 0.96] | 0.665 [0.48, 0.82] | 0.785 [0.70, 0.83] | 0.750 [0.71, 0.79] | 0.033 | 20 |
| q = 1, 40 rounds, epsilon 4 | 0.725 [0.67, 0.77] | 0.751 [0.69, 0.81] | 0.807 [0.69, 0.90] | 0.630 [0.48, 0.75] | 0.728 [0.66, 0.77] | 0.696 [0.66, 0.73] | 0.092 | 20 |
| q = 0.5, 40 rounds, epsilon 4 | 0.727 [0.67, 0.78] | 0.753 [0.70, 0.81] | 0.810 [0.69, 0.90] | 0.629 [0.48, 0.75] | 0.730 [0.66, 0.77] | 0.698 [0.66, 0.73] | 0.082 | 20 |
| q = 0.5, 80 rounds, epsilon 4 | 0.717 [0.67, 0.77] | 0.738 [0.68, 0.79] | 0.750 [0.67, 0.82] | 0.605 [0.48, 0.72] | 0.703 [0.65, 0.74] | 0.686 [0.65, 0.72] | 0.071 | 20 |
| q = 1, 40 rounds, epsilon 2 | 0.633 [0.60, 0.66] | 0.646 [0.61, 0.68] | 0.647 [0.59, 0.70] | 0.573 [0.49, 0.64] | 0.625 [0.59, 0.65] | 0.615 [0.59, 0.64] | 0.138 | 20 |
| q = 0.5, 40 rounds, epsilon 2 | 0.637 [0.60, 0.67] | 0.650 [0.62, 0.69] | 0.650 [0.59, 0.70] | 0.575 [0.49, 0.65] | 0.628 [0.59, 0.65] | 0.618 [0.60, 0.64] | 0.134 | 20 |
| q = 0.5, 80 rounds, epsilon 2 | 0.629 [0.59, 0.66] | 0.645 [0.61, 0.68] | 0.603 [0.56, 0.65] | 0.554 [0.48, 0.63] | 0.608 [0.58, 0.64] | 0.610 [0.59, 0.63] | 0.118 | 20 |
| q = 1, 40 rounds, epsilon 1 | 0.566 [0.55, 0.58] | 0.571 [0.55, 0.59] | 0.573 [0.54, 0.61] | 0.536 [0.49, 0.58] | 0.562 [0.54, 0.58] | 0.559 [0.55, 0.57] | 0.148 | 20 |
| q = 0.5, 40 rounds, epsilon 1 | 0.569 [0.55, 0.59] | 0.574 [0.55, 0.60] | 0.583 [0.55, 0.62] | 0.538 [0.49, 0.58] | 0.566 [0.55, 0.58] | 0.561 [0.55, 0.57] | 0.146 | 20 |
| q = 0.5, 80 rounds, epsilon 1 | 0.569 [0.55, 0.59] | 0.577 [0.55, 0.60] | 0.523 [0.48, 0.58] | 0.522 [0.47, 0.58] | 0.548 [0.53, 0.57] | 0.557 [0.54, 0.57] | 0.141 | 20 |
