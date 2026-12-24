# Clean-install check

**Purpose:** someone who did not write the README installs and runs DermaScan from it, without help.

**State on 24 Dec 2026:** run by Claude on a clean Linux container, from a new clone of `integration/recovery-check` (Python 3.10,
`pip install -r requirements.txt`): installation, tests and start-up with made-up results worked, and the real system refused to
start without the two files and with wrong ones, naming the problem each time. On Kaggle the real files loaded and the server
answered four validation cases correctly (`results/derm32_rehearsal_2026-12-24/`, pull request #39).

**Not done:** Windows, and a person who follows the README without help. The table below is for that person.

| Step | Expected | Result | Who, date |
|---|---|---|---|
| Clone the tagged version into a new folder | | | |
| Create the environment and install (`README.md`, Setup) | No errors | | |
| `pytest -q` | No failures. Skips are listed with a reason | | |
| Start the real system without the two files | The server stops and names the missing file | | |
| Add the two files, start again | Starts; `/health` shows `cnn-resnet18-baseline-none-v1` | | |
| Change one byte in a **copy** of a file, start with it | The server stops: "does not match the release hash" | | |
| Assess `samples/not-a-lesion.png` | Usually "Cannot assess". A recommendation is possible: the check misses its target | | |
| Assess one HAM10000 validation image, save a decision | The case is in the log with the decision | | |
| `python -m app.caselog --db caselog.db --undecided` | 0 without a decision, or the open ones listed | | |
| Time from start to first result | | minutes | |
| Where did the README not help? | | | |
