Secure-aggregation overhead per client and round with 6 clients: serialised message size and wall-clock times on one shared CPU node (times are indicative; sizes are exact). CKKS: scale 2^40, coefficient modulus 60+40+60 bits, 128-bit security. Paillier: 2048-bit key, one value per ciphertext, encryption spread over 16 processes. SecAgg excludes the pairwise key agreement.

| model | values | scheme | ciphertexts | bytes per client per round | x plaintext | encrypt (1 client) | aggregate (all clients) | decrypt |
|---|---|---|---|---|---|---|---|---|
| mlp (heart) | 5,121 | plaintext | - | 20.6 kB | 1.0 | - | - | - |
| mlp (heart) | 5,121 | secagg | 0 | 20.6 kB | 1.0 | 0.001 s | 0.000 s | 0.000 s |
| mlp (heart) | 5,121 | ckks N=8192 | 2 | 470.4 kB | 22.8 | 0.011 s | 0.006 s | 0.003 s |
| mlp (heart) | 5,121 | ckks N=16384 | 1 | 458.4 kB | 22.2 | 0.013 s | 0.008 s | 0.003 s |
| small cnn (64 px) | 187,400 | plaintext | - | 749.8 kB | 1.0 | - | - | - |
| small cnn (64 px) | 187,400 | secagg | 0 | 749.7 kB | 1.0 | 0.026 s | 0.018 s | 0.000 s |
| small cnn (64 px) | 187,400 | ckks N=8192 | 46 | 10.8 MB | 14.4 | 0.248 s | 0.154 s | 0.073 s |
| small cnn (64 px) | 187,400 | ckks N=16384 | 23 | 10.6 MB | 14.1 | 0.286 s | 0.158 s | 0.072 s |
| efficientnet-b0, all | 4,059,812 | plaintext | - | 16.2 MB | 1.0 | - | - | - |
| efficientnet-b0, all | 4,059,812 | secagg | 0 | 16.2 MB | 1.0 | 0.390 s | 0.302 s | 0.000 s |
| efficientnet-b0, all | 4,059,812 | ckks N=8192 | 992 | 233.3 MB | 14.4 | 5.831 s | 4.088 s | 1.794 s |
| efficientnet-b0, all | 4,059,812 | ckks N=16384 | 496 | 228.1 MB | 14.0 | 6.892 s | 3.723 s | 1.588 s |
| efficientnet-b0, head only | 10,248 | plaintext | - | 41.2 kB | 1.0 | - | - | - |
| efficientnet-b0, head only | 10,248 | secagg | 0 | 41.1 kB | 1.0 | 0.002 s | 0.001 s | 0.000 s |
| efficientnet-b0, head only | 10,248 | ckks N=8192 | 3 | 705.4 kB | 17.1 | 0.019 s | 0.011 s | 0.005 s |
| efficientnet-b0, head only | 10,248 | ckks N=16384 | 2 | 919.1 kB | 22.3 | 0.026 s | 0.015 s | 0.007 s |
| efficientnet-b0, lora r=4 | 171,008 | plaintext | - | 684.2 kB | 1.0 | - | - | - |
| efficientnet-b0, lora r=4 | 171,008 | secagg | 0 | 684.2 kB | 1.0 | 0.016 s | 0.011 s | 0.000 s |
| efficientnet-b0, lora r=4 | 171,008 | ckks N=8192 | 42 | 9.9 MB | 14.4 | 0.225 s | 0.137 s | 0.067 s |
| efficientnet-b0, lora r=4 | 171,008 | ckks N=16384 | 21 | 9.7 MB | 14.1 | 0.261 s | 0.153 s | 0.064 s |
| mlp (heart) | 5,121 | paillier 2048 | 5121 | 2.6 MB | 127.0 | 66.822 s | 1.182 s | 202.648 s |
