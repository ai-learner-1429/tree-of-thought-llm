python run.py \
    --backend local:Qwen/Qwen3-4B-Instruct-2507-FP8 \
    --task game24 \
    --task_start_index 900 \
    --task_end_index 1000 \
    --method_generate propose \
    --method_evaluate value \
    --method_select greedy \
    --n_evaluate_sample 3 \
    --n_select_sample 5 \
    ${@}
