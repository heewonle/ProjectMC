# -*- coding: utf-8 -*-
"""일별 매매 후보 유니버스 생성 (look-ahead 방지: D-1 종가까지의 정보만 사용).

정제된 일봉(daily_clean)을 쓰고, 거래정지 이력이 있는 종목은 후보에서 제외한다.
두 가지 유니버스를 동시에 만든다.
  - rank_val  : 전일 거래대금 상위 N        (실전 단타의 '주도주' 후보)
  - rank_rvol : 전일 상대거래량(RVOL) 상위 N (논문의 'Stocks in Play' 후보)
산출: data/interim/candidates.parquet
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import INTERIM

TOPN      = 30
MIN_PRICE = 1_000        # 동전주 제외
MIN_VAL   = 1e9          # 전일 거래대금 10억 이상
MIN_VALMA = 3e8          # 20일 평균 거래대금 3억 이상 (RVOL 분모 폭발 방지)
RVOL_WIN  = 20

def build():
    d = pd.read_parquet(os.path.join(INTERIM, "daily_clean.parquet"))
    u = pd.read_csv(os.path.join(INTERIM, "universe.csv"), dtype={"itemCode": str})
    mkt = dict(zip(u["itemCode"], u["market"]))
    # 상장폐지 종목 시장 구분 보강
    dlp = os.path.join(os.path.dirname(INTERIM), "external", "delisted_codes.csv")
    if os.path.exists(dlp):
        dl = pd.read_csv(dlp, dtype={"code": str})
        mkt.update({r["code"]: ("KOSPI" if r["market"] == "유가증권" else "KOSDAQ")
                    for _, r in dl.iterrows()})
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)

    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean().shift(1))
    d["rvol"] = d["val"] / d["val_ma"]
    d["ret"] = g["close"].pct_change()
    # 최근 20거래일이 달력상으로도 연속인지 → 거래정지 이력 배제
    d["days_span"] = g["date"].transform(lambda s: (s - s.shift(RVOL_WIN)).dt.days)
    pc = g["close"].shift(1)
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    d["atr14"] = tr.groupby(d["code"]).transform(lambda s: s.rolling(14, min_periods=14).mean())
    d["ma5"] = g["close"].transform(lambda s: s.rolling(5).mean())
    d["ma20"] = g["close"].transform(lambda s: s.rolling(20).mean())

    cols = ["close", "high", "low", "open", "volume", "val", "rvol", "ret",
            "atr14", "ma5", "ma20", "days_span"]
    prev = d[["code", "date"] + cols].copy()
    prev.columns = ["code", "date"] + ["p_" + c for c in cols]
    pg = prev.groupby("code", sort=False)
    for c in prev.columns[2:]:
        prev[c] = pg[c].shift(1)
    d = d.merge(prev, on=["code", "date"], how="left")
    d["market"] = d["code"].map(mkt)

    ok = (d["p_close"] >= MIN_PRICE) & (d["p_val"] >= MIN_VAL) & \
         (d["p_val_ma"] if "p_val_ma" in d else True) is not None
    ok = (d["p_close"] >= MIN_PRICE) & (d["p_val"] >= MIN_VAL) & \
         d["p_rvol"].notna() & d["p_atr14"].notna() & \
         (d["p_days_span"] <= 34)                      # 20거래일이 34일 이내 = 정지 없음
    # RVOL 분모 하한
    d["p_val_ma"] = d["p_val"] / d["p_rvol"]
    ok &= d["p_val_ma"] >= MIN_VALMA
    c = d[ok].copy()

    c["rank_val"] = c.groupby("date")["p_val"].rank(ascending=False, method="first")
    c["rank_rvol"] = c.groupby("date")["p_rvol"].rank(ascending=False, method="first")
    c = c[(c["rank_val"] <= TOPN) | (c["rank_rvol"] <= TOPN)].copy()
    c = c.sort_values(["date", "rank_rvol"]).reset_index(drop=True)
    p = os.path.join(INTERIM, "candidates.parquet")
    c.to_parquet(p, index=False)
    print("candidates:", c.shape, "->", p)
    print("일평균 후보수:", round(c.groupby("date").size().mean(), 1),
          "| 유니크 종목:", c["code"].nunique())
    cc = c[c.date >= "2024-01-01"]
    print("연도별:", cc.groupby(cc["date"].dt.year).size().to_dict())
    print("RVOL 상위1 평균:", round(c[c.rank_rvol == 1]["p_rvol"].mean(), 1),
          "| 중앙값:", round(c[c.rank_rvol == 1]["p_rvol"].median(), 1))
    return c

if __name__ == "__main__":
    build()
