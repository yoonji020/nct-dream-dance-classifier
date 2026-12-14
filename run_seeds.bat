@echo off
REM Seed repeats + experiment 8 (run in Anaconda Prompt after: conda activate ai_ml_final, from the repo folder)
REM Usage: run_seeds.bat
REM Needs: windows_L30, windows_L150 (+ _test), unison_L150.npz

REM 1. Re-run p4 for the original seed-42 runs (adds the ensemble row to test.csv)
for %%N in (baseline aug cnn) do python scripts\p4_eval_test.py %%N 30
for %%N in (cnn cnn_drop gru lstm cnn_unison) do python scripts\p4_eval_test.py %%N 150

REM 2. Experiment 8 (seed 42)
python scripts\p3_train_lomo.py 150 --cnn --weight
python scripts\p4_eval_test.py cnn_weight 150

REM 3. Seeds 1 and 2 (fast configs first)
for %%S in (1 2) do (
  python scripts\p3_train_lomo.py 30 --seed %%S
  python scripts\p4_eval_test.py baseline_s%%S 30
  python scripts\p3_train_lomo.py 30 --aug --seed %%S
  python scripts\p4_eval_test.py aug_s%%S 30
  python scripts\p3_train_lomo.py 30 --cnn --seed %%S
  python scripts\p4_eval_test.py cnn_s%%S 30
  python scripts\p3_train_lomo.py 150 --cnn --seed %%S
  python scripts\p4_eval_test.py cnn_s%%S 150
  python scripts\p3_train_lomo.py 150 --cnn --weight --seed %%S
  python scripts\p4_eval_test.py cnn_weight_s%%S 150
  python scripts\p3_train_lomo.py 150 --cnn --drop --seed %%S
  python scripts\p4_eval_test.py cnn_drop_s%%S 150
  python scripts\p3_train_lomo.py 150 --cnn --unison --seed %%S
  python scripts\p4_eval_test.py cnn_unison_s%%S 150
  python scripts\p3_train_lomo.py 150 --gru --seed %%S
  python scripts\p4_eval_test.py gru_s%%S 150
  python scripts\p3_train_lomo.py 150 --lstm --seed %%S
  python scripts\p4_eval_test.py lstm_s%%S 150
)

REM 4. Summary table and chart
python scripts\p6_seed_summary.py
