| Configuration | Tokens/s | Speedup | Accept. length | Draft fwd | Target fwd | Verifier fwd | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Autoregressive (target only) | 108.4 | 1.00× | — | 0 | 61,212 | 0 | 7,161 |
| Fixed window γ = 7 | 235.2 | 2.17× | 5.35 | 68,215 | 9,745 | 0 | 7,240 |
| PACER-lite (real verifier) | 246.2 | 2.27× | 6.37 | 65,768 | 8,429 | 24,816 | 7,441 |
| Oracle windows (free) | 329.6 | 3.04× | 13.37 | 57,876 | 4,261 | 0 | 7,718 |
| Oracle windows (verifier charged) | 322.7 | 2.98× | 13.37 | 57,876 | 4,261 | 20,576 | 7,907 |

Verifier overhead (charged vs free oracle, identical decisions): 6.9 tok/s, 2.1% of free-oracle throughput.
PACER-lite trails the free oracle by 83.4 tok/s: 8% of that gap is verifier compute, 92% is its window decisions.
