Backdoor defences on the setting of isic2019_backdoor. FLAME: lam = 0.001; clip-weakdp: trained weights clipped to L2 10 (about an honest update) plus noise 0.0025 per weight, not tuned. Batch-norm statistics are averaged without clipping; replace5 scales only the attacker's trained weights. Mean ± standard deviation over seeds.

| attack | aggregator | attack success rate | site-macro balanced accuracy | seeds |
|---|---|---|---|---|
| poison | flame | 0.436 ± 0.309 | 0.549 ± 0.034 | 3 |
| poison | clip-weakdp | 0.595 ± 0.028 | 0.624 ± 0.012 | 3 |
| replace5 | flame | 0.128 ± 0.009 | 0.595 ± 0.024 | 3 |
| replace5 | clip-weakdp | 0.513 ± 0.075 | 0.617 ± 0.031 | 3 |
