# DERM-30: rule files compared (validation only)

Reproduce (about 3 minutes):

```
python -m reasoning.rules_report --rules reasoning/rules/rules_v1.json \
    --rules results/derm30_rules_v2/rules_f3_fix_only.json \
    --rules results/derm30_rules_v2/rules_option_b_only.json \
    --rules reasoning/rules/rules_v2.json --out results/derm30_rules_v2
```

| Rules | Melanoma images urgent | Malignant images referred | Benign images urgent | Melanoma lesions, all images urgent | Malignant lesions, all images referred | Benign lesions, any image urgent | Combinations where urgency falls as P(mel) rises |
|---|---|---|---|---|---|---|---|
| v0.1 (active) | 140/166 | 281/293 | 194/1,210 | 75/92 | 165/176 | 134/946 | **920/2,430** |
| F3 fix only | 140/166 | 281/293 | 196/1,210 | 75/92 | 165/176 | 135/946 | 0/2,430 |
| Option B only | 148/166 | 281/293 | 237/1,210 | 79/92 | 165/176 | 160/946 | 920/2,430 |
| **v0.2 (B + F3 fix)** | **148/166** | **281/293** | **238/1,210** | **79/92** | **165/176** | **160/946** | **0/2,430** |

## Reading it

- **Option B** gives all of the melanoma gain:
  - +8 melanoma images and +4 melanoma lesions (all images) sent urgent;
  - at a cost of +43 benign images and +26 benign lesions sent urgent.

  The image figures are optimistic, because B was chosen on this same data; the nested expectation is about 87%.
- **The F3 fix** removes every monotonicity failure. It changes two validation images (one naevus, one benign
  keratosis, both now urgent). It is a safety correction and is worth having even if B were rejected.
- **The malignant criterion is unchanged by either.** 165/176 lesions (93.8%) under the primary lesion-level,
  all-images definition, below the 95% target. 281/293 images at image level. The shortfall is partly a limit
  of the network, which calls the missed cases benign, and partly a choice: in an exploratory check looser rules refer 168 of
  176 lesions, with more benign referrals (`results/derm30_referral_tradeoff/`, pull request #47).
- **Monotonicity grid.** Other-malignant probability (6 values) × uncertainty (5) × age (9) × body site (9) = 2,430
  combinations. Each sweeps P(mel) over 401 points, and a combination fails if the urgency ever drops. The
  original 41-point test grid missed the v0.1 failures.

The comparison rule files in this folder are for analysis only. `reasoning/rules/rules_v2.json` is the candidate.
