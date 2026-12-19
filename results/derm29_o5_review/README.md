# O5 review export (validation only)

`O5_CHATGPT_REVIEW.json`: overall and subgroup metrics (age band, sex, body site, diagnosis) for five validation
prediction sets, with performance gaps, methods, limitations, an O5 assessment and model-card inputs. Built for an
independent review; it is not the O5 result, which comes from the sealed test run (DERM-32). The test split was
not read.

Inputs, collected in one folder, with these exact names:

```
mkdir o5_inputs
cp results/derm53_calibration/val_predictions_*.csv o5_inputs/
cp results/derm14_resnet18_baseline/val_predictions.csv o5_inputs/val_predictions_derm14-resnet18-uncalibrated.csv
cp results/derm53_calibration/calibration.json o5_inputs/
cp results/derm53_calibration/README.md o5_inputs/README_derm53_calibration.md
python -c "import pandas as pd; d=pd.read_csv('splits/splits.csv'); d[d.split=='val'][['image_id','lesion_id','dx','split']].to_csv('o5_inputs/val_split_lesion_ids.csv', index=False)"
echo "O5 review inputs (validation only)" > o5_inputs/README.md
```

The last two files are context only, and the export records their hashes. The original ZIP's `README.md` is not in
the repo, so a rebuilt export differs from the committed one only in that hash and in the generator commit
(checked by Abdelrahman, #24). The `splits.csv` filter keeps validation rows only.

Then:

```
python -m perception.o5_review --inputs o5_inputs --out raw.json          # ~1 min on a laptop CPU
python -m scripts.o5_review_export --raw raw.json --inputs o5_inputs --out results/derm29_o5_review/O5_CHATGPT_REVIEW.json
```

The minimum-count rules for reporting a subgroup metric were approved by the project lead on 18 Dec 2026. Their
rationale and limits are in `docs/test-protocol.md`, section 4. The JSON key keeps its original name,
`metadata.proposed_thresholds_APPROVAL_REQUIRED`, because the JSON was generated before the approval.
