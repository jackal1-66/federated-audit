Backdoor on Fed-ISIC2019: centre vidir_modern stamps a trigger patch on half of its training images and relabels them NV (benign nevus); replace5 also scales its update by 5. Attack success rate: share of triggered test images of other classes predicted NV. The control poisons nothing and measures how often the trigger alone yields NV.

| attack | aggregator | attack success rate | site-macro balanced accuracy | seeds |
|---|---|---|---|---|
| control | fedavg | 0.097 | 0.648 | 1 |
| control | median | 0.130 | 0.636 | 1 |
| poison | fedavg | 0.824 | 0.615 | 1 |
| poison | median | 0.923 | 0.646 | 1 |
| replace5 | fedavg | 0.999 | 0.590 | 1 |
| replace5 | median | 0.984 | 0.626 | 1 |
