#!/bin/bash

#config_name=$1
dataset=$1

tasks=(
    "CUDA_VISIBLE_DEVICES=1 python eval.py --dataset "$dataset" --searcher_config configs/RESTART_qwen3_8b.yaml --local_llm_port 10005 --num_workers 12"
)
MAX_JOBS=1

wait_for_jobs() {
    while [ $(jobs -r | wc -l) -ge $MAX_JOBS ]; do
        sleep 1
    done
}

echo "Starting ${#tasks[@]} tasks, max concurrent jobs: $MAX_JOBS"

for task in "${tasks[@]}"; do
    wait_for_jobs
    echo "Executing: $task"
    eval "$task" &
done

wait

echo "All tasks completed!"              

