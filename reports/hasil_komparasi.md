# Hasil Komparasi Model

Data hash: `186c4143b3b86695c5d505e6a91550fb`

Seed yang digunakan: 1, 2, 3

| Model | Jumlah seed | Val Accuracy (mean ± SD) | Val Macro-F1 (mean ± SD) |
|---|---:|---:|---:|
| MLP baseline (baseline) | 3 | 0.5146 ± 0.0791 | 0.5050 ± 0.0773 |
| tl (122450079) | 3 | 0.5556 ± 0.0365 | 0.5459 ± 0.0318 |
| ae (122450088) | 3 | 0.5380 ± 0.0564 | 0.5345 ± 0.0674 |
| cnn (123450018) | 3 | 0.6901 ± 0.1114 | 0.6771 ± 0.1077 |
| trf (123450029) | 3 | 0.7310 ± 0.0405 | 0.7143 ± 0.0429 |
| HOG + Color Histogram RF (baseline_hog) | 3 | 0.2883 ± 0.0156 | 0.2595 ± 0.0230 |

## Rincian hasil setiap seed

| Model | Seed | Val Accuracy | Val Macro-F1 | Data hash |
|---|---:|---:|---:|---|
| MLP baseline (baseline) | 1 | 0.5965 | 0.5826 | `186c4143b3b86695c5d505e6a91550fb` |
| MLP baseline (baseline) | 2 | 0.5088 | 0.5044 | `186c4143b3b86695c5d505e6a91550fb` |
| MLP baseline (baseline) | 3 | 0.4386 | 0.4281 | `186c4143b3b86695c5d505e6a91550fb` |
| tl (122450079) | 1 | 0.5263 | 0.5180 | `186c4143b3b86695c5d505e6a91550fb` |
| tl (122450079) | 2 | 0.5439 | 0.5392 | `186c4143b3b86695c5d505e6a91550fb` |
| tl (122450079) | 3 | 0.5965 | 0.5805 | `186c4143b3b86695c5d505e6a91550fb` |
| ae (122450088) | 1 | 0.4737 | 0.4571 | `186c4143b3b86695c5d505e6a91550fb` |
| ae (122450088) | 2 | 0.5789 | 0.5798 | `186c4143b3b86695c5d505e6a91550fb` |
| ae (122450088) | 3 | 0.5614 | 0.5667 | `186c4143b3b86695c5d505e6a91550fb` |
| cnn (123450018) | 1 | 0.7544 | 0.7393 | `186c4143b3b86695c5d505e6a91550fb` |
| cnn (123450018) | 2 | 0.7544 | 0.7393 | `186c4143b3b86695c5d505e6a91550fb` |
| cnn (123450018) | 3 | 0.5614 | 0.5527 | `186c4143b3b86695c5d505e6a91550fb` |
| trf (123450029) | 1 | 0.6842 | 0.6648 | `186c4143b3b86695c5d505e6a91550fb` |
| trf (123450029) | 2 | 0.7544 | 0.7389 | `186c4143b3b86695c5d505e6a91550fb` |
| trf (123450029) | 3 | 0.7544 | 0.7393 | `186c4143b3b86695c5d505e6a91550fb` |
| HOG + Color Histogram RF (baseline_hog) | 1 | 0.2973 | 0.2789 | `186c4143b3b86695c5d505e6a91550fb` |
| HOG + Color Histogram RF (baseline_hog) | 2 | 0.2703 | 0.2341 | `186c4143b3b86695c5d505e6a91550fb` |
| HOG + Color Histogram RF (baseline_hog) | 3 | 0.2973 | 0.2655 | `186c4143b3b86695c5d505e6a91550fb` |
