@echo off
REM Experiment 9: GRU 5s + part-window weight 0.3, seeds 42 / 1 / 2, then summary
python scripts\p3_train_lomo.py 150 --gru --weight
python scripts\p4_eval_test.py gru_weight 150
for %%S in (1 2) do (
  python scripts\p3_train_lomo.py 150 --gru --weight --seed %%S
  python scripts\p4_eval_test.py gru_weight_s%%S 150
)
python scripts\p6_seed_summary.py
