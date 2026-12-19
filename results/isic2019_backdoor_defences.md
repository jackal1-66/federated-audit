Backdoor defences on the setting of isic2019_backdoor (one seed). FLAME: lam = 0.001; clip-weakdp: trained weights clipped to L2 10 (about an honest update) plus noise 0.0025 per weight, not tuned. Batch-norm statistics are averaged without clipping; replace5 scales only the attacker's trained weights.

| attack | aggregator | attack success rate | site-macro balanced accuracy | seeds |
|---|---|---|---|---|
| poison | flame | 0.792 | 0.516 | 1 |
| poison | clip-weakdp | 0.622 | 0.612 | 1 |
| replace5 | flame | 0.130 | 0.594 | 1 |
| replace5 | clip-weakdp | 0.544 | 0.611 | 1 |
