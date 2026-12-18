# Design change log

From 21 Dec 2026 the design report is the contract. Record every deviation here.

| Date | Change | Reason | Agreed by |
|---|---|---|---|
| 2026-12-18 (proposed; active once this PR is approved and merged) | Active rules `fuzzy-v0.1-draft` → `fuzzy-v0.2` (`reasoning/rules/rules_v2.json`). (1) The melanoma membership terms move down by 0.075 (DERM-27 Option B). (2) Floor F3 is conditioned on a new monotone term, "melanoma medium or higher", in place of "medium". | (1) Breakpoints tuned for the served ResNet-18 at T = 1.4213. Validation: 148/166 melanoma images urgent (optimistic; nested expectation about 87%), 281/293 malignant referred, 238/1,210 benign urgent; lesion level, all images: 79/92 and 165/176 (`docs/decisions/derm27-option-b.md`). (2) A fine-grid check found that, in v0.1 as well, F3 switched off before F2 switched on: in a band about 0.015 wide near P(mel) 0.45, older patients went from urgent to routine as melanoma evidence rose (QR2): 920 of 2,430 grid combinations in v0.1, 0 in v0.2 (`results/derm30_rules_v2/`). The F3 fix alone changes two validation images (a naevus and a benign keratosis, now urgent). | Project lead (pending formal approval) |
