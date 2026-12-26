# Bearing fault detection: pilot study on substitute data

**No thruster or underwater data is used.** This part uses Paderborn University's industrial ball
bearings on a test rig. The low-cost sensor is a **simulation**. The temperature test is
**reduced**: the engine dataset holds no raw vibration signals, so only summary RMS values were tested.

## Get the data
The recordings are too large to include here. Download them from the links under "Data sources", then:
- Extract the bearing recordings into one folder that holds `K001` to `K006` and the 14 damaged bearings
  listed in `code/paderborn.py`, each in its own folder.
- Leave the engine file (`Engine Journal Bearings Dataset.zip`) zipped.

## Run everything
From this folder:
```
pip install -r code/requirements.txt
python code/run_all.py "path/to/bearing/folder" "path/to/Engine Journal Bearings Dataset.zip"
```
Takes about five minutes and overwrites `tables` and `figures`. Leave out the second path to skip the engine test.
Tested with Python 3.11.9, numpy 2.4.6, scipy 1.17.1, pandas 3.1.2 and matplotlib 3.11.2.

## Files
| File | What it does |
|---|---|
| `code/features.py` | Cuts recordings into 1-second windows; computes RMS, kurtosis, crest factor, band energies; simulates the cheap sensor |
| `code/detector.py` | Learns "healthy", scores distance from it, makes one decision per recording |
| `code/paderborn.py` | Train / calibration / test roles, rotation of the unseen healthy bearing, error counts |
| `code/engine.py` | Reduced temperature test on the engine reports' RMS values |
| `code/figures.py` | Draws the figures |
| `code/run_all.py` | Runs the above |
| `code/inspect_paderborn.py`, `code/check_paderborn.py` | Show file structure and data quality (no analysis) |
| `code/inspect_engine.py`, `code/inspect_engine_reports.py` | Show what the engine CSV files and Word/RTF reports contain (no analysis) |
| `tables/summary_by_condition.csv` | Counts for one split (seed 0), by operating condition |
| `tables/summary_by_bearing.csv` | The same, for each bearing and rotation. Read this one before quoting a rate |
| `tables/summary_all_conditions_20_splits.csv` | **Headline rates**: median and range over 20 random splits, all conditions pooled |
| `tables/summary_each_bearing_20_splits.csv` | Error rate for each bearing and condition, with damage size and make |
| `tables/sensitivity_to_random_split.csv` | Min / median / max error rate over 20 random splits |
| `tables/decisions_per_recording.csv`, `tables/features_per_window.csv` | Full detail |

## Engine temperature test (reduced)
Tables start with `engine_`; the figure is `fig5`. One value per test run and condition, matched on speed and
humidity; a test run is never in both training and testing. Left out: 11 reports (listed in
`engine_reports_left_out.csv`). The rules were fixed before seeing healthy-against-faulty results, except
`engine_effect_sizes.csv`, which was added afterwards and is descriptive only.
The smaller engine zip is not used: its CSV files overlap each other.

## Choices made (Paderborn)
- **Damaged bearings:** all 14 with real damage in Lessmeier et al. 2016, Table 5. Artificial damage left out.
- **Damage size groups** (level 1 against levels 2 and 3) were chosen after seeing the results: exploratory.
- **Timestamps ignored.** Some files have faulty timestamps, but the motor current wave stays regular
  when counted by sample number, so signals are treated as steady 64 kHz sampling.
- **Copies removed:** four KA04 recordings are exact copies of others.
- **Unsteady recording removed:** `N09_M07_F10_KA04_13`; its motor speed swung between 680 and 1276 rpm
  instead of holding 900 rpm. That leaves 1595 recordings.
- **Windows:** first four 1-second windows per recording (a few files are some samples short and give three).
- **Split:** per bearing and condition, 8 recordings train, 6 calibrate, 6 test. The unseen healthy
  bearing and the damaged bearings are never trained on.
- **Decision:** median window score of a recording above the threshold = alarm.
- **Counting:** damaged recordings are judged once per rotation, so "240 decisions" would be 40 distinct
  recordings (six rotations).
- **"All four conditions" training** is an addition to the original plan. Its combination with the simulated
  low-cost sensor (`fig7`) was noticed after seeing the results: exploratory.
- **Simulated noise:** ADXL345 datasheet Rev. E, pages 4 and 33: 16.5 mg rms at 3.2 kHz. The vibration
  unit is not stated in the files, so both g and m/s2 are tried, plus 3x and 10x.

## Data sources
- Paderborn bearing data centre; copy downloaded from https://zenodo.org/records/15845309
  (that copy is marked CC BY 4.0; the original data is licensed for non-commercial use, CC BY-NC 4.0).
- Engine data: Riaz et al., https://data.mendeley.com/datasets/3fcrrdjjvk/5 (CC BY 4.0).
- Lessmeier et al., PHM Society European Conference 2016.
