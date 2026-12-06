#!/bin/bash

set -e
set -o pipefail

mkdir -p experiments/baseline/logs

# Original evaluation using the top 30,000 words
./compute-accuracy vectors.bin 30000 \
    < questions-words.txt 2>&1 \
    | tee experiments/baseline/logs/english_baseline_evaluation.txt

# Additional evaluation using the full vocabulary
./compute-accuracy vectors.bin \
    < questions-words.txt 2>&1 \
    | tee experiments/baseline/logs/english_baseline_full_vocab_evaluation.txt
