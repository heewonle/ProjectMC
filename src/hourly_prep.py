# -*- coding: utf-8 -*-
"""60분봉 → (종목,날짜)별 장중 테이블 구성 + 일봉 대조 QA.

한국 정규장 09:00~15:30 이므로 60분봉은 09,10,11,12,13,14시 6개 바가 생긴다.
14시 바는 15:20~15:30 종가 동시호가를 포함하지 않으므로, 종가 청산은 일봉 종가를 쓴다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW_H, INTERIM

def load():
    h = pd.read_parquet(os.path.join(RAW_H, "hourly.parquet"))
    h["dt"] = pd.to_datetime(h["dt"], utc=True).dt.tz_convert("Asia/Seoul")
    h["date"] = h["dt"].dt.normalize().dt.tz_localize(None)
    h["hh"] = h["dt"].dt.hour
    h = h[(h["hh"] >= 9) & (h["hh"] <= 15)]
    h = h.sort_values(["code", "dt"]).reset_index(drop=True)
    return h

def qa(h):
    """시간봉 집계 vs 네이버 일봉 대조 (정합성 확인)."""
    d = pd.read_parquet(os.path.join(INTERIM, "daily_clean.parquet"))
    agg = h.groupby(["code", "date"]).agg(h_open=("open", "first"), h_high=("high", "max"),
                                          h_low=("low", "min"), h_close=("close", "last"),
                                          nbar=("close", "size")).reset_index()
    m = agg.merge(d[["code", "date", "open", "high", "low", "close"]], on=["code", "date"], how="inner")
    m = m[m["date"].between("2024-01-02", "2026-09-21")]
    for a, b in (("h_open", "open"), ("h_high", "high"), ("h_low", "low"), ("h_close", "close")):
        e = (m[a] / m[b] - 1).abs()
        print(f"  {a:8s}vs{b:6s} 중앙오차={e.median():.5f} 90%={e.quantile(.9):.5f} >1%비율={(e>0.01).mean():.3%}")
    print("  바 개수 분포:", m["nbar"].value_counts().head(5).to_dict())
    return m

def build(h):
    """(code,date) 단위 장중 특징 테이블."""
    h = h.copy()
    h["tp"] = (h["high"] + h["low"] + h["close"]) / 3
    h["pv"] = h["tp"] * h["volume"]
    g = h.groupby(["code", "date"], sort=False)
    h["bar"] = g.cumcount()                          # 0=09시 … 5=14시
    h["cum_pv"] = g["pv"].cumsum()
    h["cum_v"] = g["volume"].cumsum()
    h["vwap"] = np.where(h["cum_v"] > 0, h["cum_pv"] / h["cum_v"], h["close"])
    # 개장 레인지(첫 바)
    first = h[h["bar"] == 0].set_index(["code", "date"])[["open", "high", "low", "close", "volume"]]
    first.columns = ["or_open", "or_high", "or_low", "or_close", "or_vol"]
    h = h.merge(first, left_on=["code", "date"], right_index=True, how="left")
    return h

if __name__ == "__main__":
    h = load()
    print("시간봉:", h.shape, "종목:", h["code"].nunique(),
          "기간:", h["date"].min().date(), "~", h["date"].max().date())
    print("\n[QA] 시간봉 집계 vs 일봉:")
    qa(h)
    t = build(h)
    p = os.path.join(INTERIM, "intraday.parquet")
    t.to_parquet(p, index=False)
    print("\nsaved", p, t.shape)
