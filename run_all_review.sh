#!/bin/sh
# every step resumes: rerun this file after an interruption
[ -f results/stage7_review.csv ] || python run_stage7_review.py > results/stage7_review.log 2>&1
[ -f results/stage7b_hho.csv ] || python run_stage7b_hho.py > results/stage7b_hho.log 2>&1
for p in cap rf big rf; do python run_stage8_review.py $p >> results/stage8_$p.log 2>&1 || echo "$p failed"; done
