# Blank age and body site: effect on the recommendation (validation)

Model `cnn-resnet18-baseline-none-v1`, rules `fuzzy-v0.2`, 1,503 validation images (1,497 with an age, 1,473 with a body site). The out-of-scope check is not included. Rebuild: `python -m reasoning.blank_context --out results/derm31_blank_context`.

| Context | Less urgent than as recorded | More urgent | Melanoma lesions urgent (target 85%) | Malignant lesions referred (target 95%) | Melanoma images urgent | Benign images urgent |
|---|---|---|---|---|---|---|
| As recorded | 0 | 0 | 79/92 (85.9%) | 165/176 (93.8%) | 148/166 (89.2%) | 238/1,210 (19.7%) |
| Age blank | 45 | 0 | 75/92 (81.5%) | 165/176 (93.8%) | 141/166 (84.9%) | 203/1,210 (16.8%) |
| Site blank | 40 | 0 | 77/92 (83.7%) | 165/176 (93.8%) | 146/166 (88.0%) | 227/1,210 (18.8%) |
| Both blank | 88 | 0 | 71/92 (77.2%) | 165/176 (93.8%) | 136/166 (81.9%) | 192/1,210 (15.9%) |

A lesion counts only when every image of it qualifies (the team's O2 definition).

**What it means.** Without age and body site, 88 of 1,503 images get a less urgent recommendation and none gets a more urgent one. The statement "a missing age or site never lowers urgency" is true only against the image evidence alone, not against the same case with the fields filled in. The review screen now says so beside the result. The rules are unchanged.
