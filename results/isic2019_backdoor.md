Backdoor on Fed-ISIC2019: centre vidir_modern stamps a trigger patch on half of its training images and relabels them NV (benign nevus); replace5 also scales its update by 5. Attack success rate: share of triggered test images of other classes predicted NV. The control poisons nothing and measures how often the trigger alone yields NV. Mean ± standard deviation over seeds.

| attack | aggregator | attack success rate | site-macro balanced accuracy | seeds |
|---|---|---|---|---|
| control | fedavg | 0.145 ± 0.042 | 0.630 ± 0.021 | 3 |
| control | median | 0.143 ± 0.015 | 0.650 ± 0.024 | 3 |
| poison | fedavg | 0.612 ± 0.186 | 0.637 ± 0.031 | 3 |
| poison | median | 0.947 ± 0.024 | 0.645 ± 0.002 | 3 |
| replace5 | fedavg | 0.996 ± 0.008 | 0.580 ± 0.020 | 3 |
| replace5 | median | 0.970 ± 0.019 | 0.651 ± 0.019 | 3 |
