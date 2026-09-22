# -*- coding: utf-8 -*-
"""전진검증이 읽는 일봉 소스 — 백테스트와 동일해야 한다.

백테스트 패널은 run_regime.load_clean() 을 쓰고, 그건
data/raw/daily/daily_long.parquet 에 거래정지·OHLC모순 필터를 건 것이다.
전진검증이 다른 파일(daily_clean.parquet)을 읽으면 같은 날 같은 종목에
다른 RVOL이 나올 수 있다. 그러면 T2(선정 재현성)가 측정하는 것이
'실시간 vs 백테스트'가 아니라 '파일 A vs 파일 B'가 되어버린다.

load_clean()은 600만 행을 통째로 읽는다. 여기서는 필요한 구간만 잘라 쓴다.
필터는 load_clean()과 글자 그대로 같다.
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import RAW_D, RESULTS

LONG = os.path.join(RAW_D, "daily_long.parquet")
# 전진검증 기록 디렉터리. 테스트는 PROJECTMC_LIVE_DIR 로 딴 데를 가리킨다.
LIVE = os.environ.get("PROJECTMC_LIVE_DIR") or os.path.join(RESULTS, "live")
os.makedirs(LIVE, exist_ok=True)
COLS = ["code", "date", "open", "high", "low", "close", "volume"]


def _filter(d):
    """run_regime.load_clean() 과 동일한 정제."""
    halt = (d[["open", "high", "low"]] <= 0).any(axis=1) | (d["volume"] <= 0)
    bad = (d["high"] < d["low"]) | (d["high"] < d["open"]) | (d["high"] < d["close"]) | \
          (d["low"] > d["open"]) | (d["low"] > d["close"])
    return d[~halt & ~bad].sort_values(["code", "date"]).reset_index(drop=True)


def recent(upto, lookback_days=90):
    """upto(포함)까지의 최근 구간을 정제해 돌려준다."""
    upto = pd.Timestamp(upto)
    lo = upto - pd.Timedelta(days=lookback_days)
    d = pd.read_parquet(LONG, columns=COLS,
                        filters=[("date", ">=", lo), ("date", "<=", upto)])
    if not len(d):
        d = pd.read_parquet(LONG, columns=COLS)
        d = d[(d["date"] >= lo) & (d["date"] <= upto)]
    return _filter(d)


def last_date():
    d = pd.read_parquet(LONG, columns=["date"])
    return d["date"].max().date()
