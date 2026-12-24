# Sample inputs

No patient image is stored here (Ground rule 9). There are two kinds of input:

**1. Drawn pictures, for checking that the program runs.** They are not lesions, and what the model says about them means nothing.

```
python -m scripts.make_samples        # writes the files below into samples/
```

The last column is what should happen. The three pictures have not been tried with the real model yet.

| File | What it is for | Expected |
|---|---|---|
| `drawn-lesion.png` | A drawn spot on a plain background | Any result, or "Cannot assess" |
| `drawn-lesion-blurred.png` | The same, strongly blurred | "Cannot assess" with the real model |
| `not-a-lesion.png` | A drawn landscape | Usually "Cannot assess" with the real model |
| `not-an-image.png` | A text file with the wrong name | "Cannot assess this file" |

**2. Real images, for the demo and the usability study.** Take them from your own copy of HAM10000 (`data/README.md`). Use
**validation images only**. The six cases for the study, with age and site, are in `results/usability/session_cases.csv`.
Never use an image marked `test` in `splits/splits.csv`.
