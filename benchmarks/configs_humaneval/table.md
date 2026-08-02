| Configuration | Tokens/s | Speedup | Accept. length | Draft fwd | Target fwd | Verifier fwd | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Autoregressive (target only) | 107.9 | 1.00× | — | 0 | 61,212 | 0 | 7,161 |
| Fixed window γ = 7 | 234.6 | 2.18× | 5.35 | 68,215 | 9,745 | 0 | 7,240 |
| PACER-lite (real verifier) | 247.6 | 2.30× | 8.02 | 71,398 | 6,873 | 24,664 | 7,779 |
| Oracle without pre-verifier overhead | 290.0 | 2.69× | 13.35 | 67,181 | 4,267 | 0 | 7,718 |
| Oracle with pre-verifier overhead | 283.1 | 2.62× | 13.35 | 67,181 | 4,267 | 21,004 | 7,811 |

Pre-verifier overhead (same oracle decisions): 6.9 tok/s, 2.4% of free-oracle throughput.
PACER-lite trails the free oracle by 42.3 tok/s: 16% of that gap is verifier compute, 84% is its window decisions.
