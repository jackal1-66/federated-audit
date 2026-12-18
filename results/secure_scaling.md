Cost of dropout-tolerant secure aggregation for one round as the number of clients grows (t = n // 2 + 1; dropped: clients that leave after key sharing). Bytes: all protocol messages (keys, encrypted shares, inputs, unmasking shares or partial decryptions; not the model broadcast) divided by n. Client: masking or encryption plus partial decryption; server: unmasking, or adding and fusing. One shared CPU node; times are indicative. Bonawitz: X25519, ChaCha20, Shamir over GF(2^521 - 1), arithmetic mod 2^64. Threshold CKKS: OpenFHE, ring dimension 16384, 128-bit security.

| scheme | model | values | clients | t | dropped | bytes per client | client | server | max abs error |
|---|---|---|---|---|---|---|---|---|---|
| bonawitz | mlp (heart) | 5,121 | 4 | 3 | 0 | 44.2 kB | 0.000 s | 0.000 s | 4.3e-10 |
| bonawitz | mlp (heart) | 5,121 | 8 | 5 | 0 | 47.1 kB | 0.001 s | 0.000 s | 7.1e-10 |
| bonawitz | mlp (heart) | 5,121 | 8 | 5 | 1 | 41.8 kB | 0.001 s | 0.001 s | 6.0e-10 |
| bonawitz | mlp (heart) | 5,121 | 16 | 9 | 0 | 53.0 kB | 0.001 s | 0.002 s | 9.1e-10 |
| bonawitz | mlp (heart) | 5,121 | 16 | 9 | 1 | 50.3 kB | 0.001 s | 0.003 s | 9.0e-10 |
| bonawitz | mlp (heart) | 5,121 | 32 | 17 | 0 | 64.8 kB | 0.002 s | 0.008 s | 1.4e-09 |
| bonawitz | mlp (heart) | 5,121 | 32 | 17 | 3 | 60.5 kB | 0.002 s | 0.014 s | 1.3e-09 |
| bonawitz | mlp (heart) | 5,121 | 64 | 33 | 0 | 88.4 kB | 0.005 s | 0.056 s | 2.1e-09 |
| bonawitz | mlp (heart) | 5,121 | 64 | 33 | 6 | 83.8 kB | 0.005 s | 0.082 s | 2.2e-09 |
| bonawitz | efficientnet-b0, lora r=4 | 171,008 | 4 | 3 | 0 | 1.4 MB | 0.006 s | 0.004 s | 4.5e-10 |
| bonawitz | efficientnet-b0, lora r=4 | 171,008 | 8 | 5 | 0 | 1.4 MB | 0.008 s | 0.008 s | 7.3e-10 |
| bonawitz | efficientnet-b0, lora r=4 | 171,008 | 8 | 5 | 1 | 1.2 MB | 0.008 s | 0.013 s | 6.9e-10 |
| bonawitz | efficientnet-b0, lora r=4 | 171,008 | 16 | 9 | 0 | 1.4 MB | 0.015 s | 0.016 s | 1.1e-09 |
| bonawitz | efficientnet-b0, lora r=4 | 171,008 | 16 | 9 | 1 | 1.3 MB | 0.014 s | 0.028 s | 1.1e-09 |
| bonawitz | efficientnet-b0, lora r=4 | 171,008 | 32 | 17 | 0 | 1.4 MB | 0.028 s | 0.038 s | 1.7e-09 |
| bonawitz | efficientnet-b0, lora r=4 | 171,008 | 32 | 17 | 3 | 1.3 MB | 0.029 s | 0.105 s | 1.6e-09 |
| bonawitz | efficientnet-b0, lora r=4 | 171,008 | 64 | 33 | 0 | 1.4 MB | 0.055 s | 0.115 s | 2.4e-09 |
| bonawitz | efficientnet-b0, lora r=4 | 171,008 | 64 | 33 | 6 | 1.3 MB | 0.056 s | 0.396 s | 2.3e-09 |
| threshold-ckks | mlp (heart) | 5,121 | 4 | 3 | 0 | 2.0 MB | 0.027 s | 0.106 s | 7.0e-12 |
| threshold-ckks | mlp (heart) | 5,121 | 8 | 5 | 0 | 2.0 MB | 0.027 s | 0.189 s | 6.6e-12 |
| threshold-ckks | mlp (heart) | 5,121 | 8 | 5 | 1 | 1.8 MB | 0.030 s | 0.174 s | 6.5e-12 |
| threshold-ckks | mlp (heart) | 5,121 | 16 | 9 | 0 | 2.0 MB | 0.027 s | 0.384 s | 7.6e-12 |
| threshold-ckks | mlp (heart) | 5,121 | 32 | 17 | 0 | 2.0 MB | 0.027 s | 0.713 s | 7.6e-12 |
| threshold-ckks | mlp (heart) | 5,121 | 64 | 33 | 0 | 2.0 MB | 0.027 s | 1.403 s | 9.5e-12 |
