# Referring more cancers: what it would cost (exploratory, validation only)

Rules `fuzzy-v0.2`, 1,503 validation images, without the out-of-scope check. Rebuild: `python -m reasoning.referral_tradeoff --out results/derm30_referral_tradeoff`.

**Nothing here is active or proposed.** The three malignancy terms are moved together in a copy; the rule file is unchanged.

| Move of the malignancy terms | Malignant lesions referred (target 95%) | Benign images referred | Benign images urgent |
|---|---|---|---|
| none (active rules) | 165/176 (93.8%) | 381/1,210 (31.5%) | 238/1,210 (19.7%) |
| -0.025 | 166/176 (94.3%) | 388/1,210 (32.1%) | 238/1,210 (19.7%) |
| -0.05 | 167/176 (94.9%) | 403/1,210 (33.3%) | 238/1,210 (19.7%) |
| -0.075 | 167/176 (94.9%) | 417/1,210 (34.5%) | 239/1,210 (19.8%) |
| -0.1 | 167/176 (94.9%) | 437/1,210 (36.1%) | 240/1,210 (19.8%) |
| -0.1125 | 167/176 (94.9%) | 447/1,210 (36.9%) | 240/1,210 (19.8%) |
| -0.125 | 167/176 (94.9%) | 455/1,210 (37.6%) | 240/1,210 (19.8%) |
| -0.1375 | 168/176 (95.5%) | 459/1,210 (37.9%) | 240/1,210 (19.8%) |
| -0.15 | 168/176 (95.5%) | 471/1,210 (38.9%) | 240/1,210 (19.8%) |

**What it means.** The shortfall on O2 is partly a choice. Moving the terms far enough reaches the target on these images, and many more benign lesions are then referred. It does not find the lesions the network is surest are benign.

**How much would hold on new data?** The table chooses and counts on the same images, so it is optimistic. When the move is chosen on half of the malignant lesions and counted on the other half (100 halves), referral goes from 93.8% to 94.5% on average, and halves that reach 95% go from 28 to 50. In 35 halves no move reached the target, and the largest was used. The halves overlap, so these are not probabilities.
