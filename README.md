# QWARRIORS - Phase 2 (Environment + Data Pipeline)

Simulated transactions only. Not connected to NPCI, Google Pay, PhonePe, or Paytm.

## Steps (PowerShell, inside this folder)
1. Download PaySim from https://www.kaggle.com/datasets/ealaxi/paysim1 and place the CSV at
   `dataset\PS_20174392719_1491204439457_log.csv` (exact filename).
2. `powershell -ExecutionPolicy Bypass -File .\setup.ps1`
3. `.\.venv\Scripts\Activate.ps1`
4. `python dataset\prepare_data.py`
5. `python data_utils.py`

Then paste the printed DATA REPORT (or the full error) back into the chat.

Expected deterministic split sizes: train 3000 (300 fraud), val 1000 (100), test 1000 (100),
train_quantum 600 (60 fraud). Feature sets: 18 / 15 / 13 / 10 features.
