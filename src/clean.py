# -*- coding: utf-8 -*-
"""일봉 데이터 정제 + 상장폐지 종목 편입.

네이버 원본에는 거래정지일이 open=high=low=0, volume=0, close=전일종가 로 들어온다.
이를 제거하지 않으면 RVOL(상대거래량)이 무한대로 튀어 '거래재개 종목'만 후보로 뽑히고
수익률도 inf 가 된다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW_D, INTERIM

def main():
    d = pd.read_parquet(os.path.join(RAW_D, "daily.parquet"))
    # 생존편향 보정: 2024~2026년 부실 상장폐지 종목을 합친다.
    dl_path = os.path.join(RAW_D, "delisted_daily.parquet")
    if os.path.exists(dl_path):
        dl = pd.read_parquet(dl_path)
        dl = dl[~dl["code"].isin(set(d["code"]))]
        d = pd.concat([d, dl], ignore_index=True)
        print(f"상장폐지 종목 편입: {dl['code'].nunique()}종목 {len(dl):,}행")
    else:
        print("경고: delisted_daily.parquet 없음 → 생존편향 미보정")
    n0 = len(d)
    halt = (d[["open", "high", "low"]] <= 0).any(axis=1) | (d["volume"] <= 0)
    print(f"거래정지/무거래 행 제거: {halt.sum():,} / {n0:,} ({halt.mean():.2%})")
    d = d[~halt].copy()
    # OHLC 정합성 검사
    bad = (d["high"] < d["low"]) | (d["high"] < d["open"]) | (d["high"] < d["close"]) | \
          (d["low"] > d["open"]) | (d["low"] > d["close"])
    print(f"OHLC 모순 행 제거: {bad.sum():,}")
    d = d[~bad].copy()
    # 일간 변동 상한 검사 (가격제한폭 ±30%, 수정주가 이벤트는 예외로 남김)
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    d["ret"] = d.groupby("code")["close"].pct_change()
    ext = d["ret"].abs() > 0.33
    print(f"±33% 초과 변동(액면분할/병합 흔적) 행: {ext.sum():,} — 플래그만 표시")
    d["split_flag"] = ext
    p = os.path.join(INTERIM, "daily_clean.parquet")
    d.drop(columns=["ret"]).to_parquet(p, index=False)
    print("saved", p, d.shape, "codes:", d["code"].nunique())

if __name__ == "__main__":
    main()
