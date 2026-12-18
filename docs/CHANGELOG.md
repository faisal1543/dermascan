# Design change log

From 21 Dec 2026 the design report is the contract. Record every deviation here.

| Date | Change | Reason | Agreed by |
|---|---|---|---|
| 2026-12-18 (fallback; merge only if Option B / PR #31 is rejected) | Active rules `fuzzy-v0.1-draft` → `fuzzy-v0.1.1` (`reasoning/rules/rules_v1_1.json`): F3 conditioned on the monotone term "melanoma medium or higher". Option B is not applied | QR2 safety: in v0.1, urgency falls as P(mel) rises in 920 of 2,430 grid combinations; 0 in v0.1.1. Validation: 140/166 melanoma and 281/293 malignant images unchanged; benign urgent 194 → 196/1,210 | Project lead (pending review) |
