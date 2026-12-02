Gradient inversion of a single-step client update on Fed-ISIC2019 (64 x 64 crops, small CNN at initialisation, labels known, 2,000 Adam iterations). DP settings are one DP-SGD step with clip norm 1 and noise multiplier sigma. PSNR (random image: about 7-8 dB) and SSIM after matching reconstructions to originals; mean and std over 4 trials.

| batch size | no DP | clip only | sigma 0.1 | sigma 1.0 |
|---|---|---|---|---|
| 1 | 26.9 ± 5.6 dB, SSIM 0.60 ± 0.28 | 26.0 ± 5.3 dB, SSIM 0.55 ± 0.26 | 9.3 ± 0.6 dB, SSIM 0.01 ± 0.00 | 9.2 ± 0.6 dB, SSIM 0.01 ± 0.00 |
| 4 | 12.2 ± 1.4 dB, SSIM 0.13 ± 0.03 | 12.1 ± 1.3 dB, SSIM 0.13 ± 0.03 | 7.6 ± 0.5 dB, SSIM 0.01 ± 0.00 | 7.4 ± 0.4 dB, SSIM 0.01 ± 0.00 |
| 16 | 12.1 ± 0.7 dB, SSIM 0.05 ± 0.01 | 12.2 ± 0.6 dB, SSIM 0.06 ± 0.00 | 7.5 ± 0.3 dB, SSIM 0.01 ± 0.00 | 7.2 ± 0.2 dB, SSIM 0.01 ± 0.00 |
