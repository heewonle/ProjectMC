#!/bin/sh
# 재무 패널이 바뀐 뒤 fundamental → holding → mix 연구를 순서대로 다시 돌린다.
# 사용: sh src/rerun_all_fund.sh > results/rerun.log 2>&1
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY="python -W ignore"
rm -f data/interim/mix_streams.parquet data/interim/mix_streams_v2.parquet data/interim/div_yield.parquet
echo "== study";       $PY src/fundamental/study.py
echo "== risk";        $PY src/fundamental/risk.py --all
echo "== robustness";  $PY src/fundamental/robustness.py
echo "== ops_spec";    $PY src/fundamental/ops_spec.py
echo "== fund figs";   $PY src/fundamental/figures.py
echo "== horizon";     $PY src/holding/horizon.py
echo "== horizon L";   $PY src/holding/horizon.py --large
echo "== persistence"; $PY src/holding/persistence.py
echo "== exits";       $PY src/holding/exits.py
echo "== hold figs";   $PY src/holding/figures.py
echo "== dividends";   $PY src/mix/dividends.py
echo "== streams";     $PY src/mix/streams.py
echo "== mix";         $PY src/mix/mix.py
echo "== mix tr";      $PY src/mix/mix.py --tr
echo "== mix figs";    $PY src/mix/figures.py && $PY src/mix/figures.py --tr
echo "== done"
