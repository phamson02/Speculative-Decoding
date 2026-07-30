| Configuration | Tokens/s | Speedup | Accept. length | Draft fwd | Target fwd | Verifier fwd | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Autoregressive (target only) | 107.9 | 1.00× | — | 0 | 61,212 | 0 | 7,161 |
| Fixed window γ = 7 | 234.6 | 2.18× | 5.35 | 68,215 | 9,745 | 0 | 7,240 |
| PACER-lite (real verifier) | 250.2 | 2.32× | 7.24 | 67,521 | 7,489 | 24,307 | 7,779 |
| Oracle windows (free) | 328.9 | 3.05× | 13.37 | 57,876 | 4,261 | 0 | 7,718 |
| Oracle windows (verifier charged) | 321.6 | 2.98× | 13.37 | 57,876 | 4,261 | 20,576 | 7,907 |

Verifier overhead (charged vs free oracle, identical decisions): 7.3 tok/s, 2.2% of free-oracle throughput.
PACER-lite trails the free oracle by 78.7 tok/s: 9% of that gap is verifier compute, 91% is its window decisions.
