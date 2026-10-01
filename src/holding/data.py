# -*- coding: utf-8 -*-
"""보유기간 연구 공통 자료 — 월말 가격·추세 상태 행렬, 코스피, 진입 후보.

월 단위로 본다: 진입·청산 판단은 월말 종가(동시호가), 수익은 월말→월말.
  Pm   월말 수정종가 (상장폐지 이후 NaN → 보유 중이면 마지막 가격에 현금화 = 수익 0)
  MR   월 수익률 (NaN → 0)
  TR   월말 '추세 상태' : 종가 > 200일선 이고 200일선이 한 달 전보다 높음
  GAP  종가 / 200일선
  K    코스피 월 수익률
진입 후보는 fundamental 연구의 월말 유니버스(study.load — 유동성·시총·재무 1년 이상)를 쓴다.
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
for p in (SRC, os.path.join(SRC, "fundamental")):
    if p not in sys.path:
        sys.path.insert(0, p)
from common import INTERIM, RESULTS      # noqa: E402

OUT = os.path.join(RESULTS, "holding")
CACHE = os.path.join(INTERIM, "holding_mats.pkl")
os.makedirs(OUT, exist_ok=True)


def mats():
    if os.path.exists(CACHE):
        return pd.read_pickle(CACHE)
    import risk, study
    px, cal = risk.daily_matrix()
    ym = px.index.to_period("M")
    Pm = px.groupby(ym).last()
    # 상장폐지 이후 달은 NaN 이어야 한다 — groupby.last 는 그 달 안의 마지막 유효값만 본다(OK)
    MR = (Pm / Pm.shift(1) - 1)
    ma = px.rolling(200, min_periods=150).mean()
    gap = (px / ma).groupby(ym).last()
    slope = (ma / ma.shift(21)).groupby(ym).last()
    TR = (gap > 1) & (slope > 1)
    TR = TR.where(gap.notna())
    idx = study.index_monthly()
    K = idx["KOSPI_lvl"].pct_change()
    m = dict(Pm=Pm, MR=MR, GAP=gap, TR=TR, K=K)
    pd.to_pickle(m, CACHE)
    return m


def entries(min_mcap=5e10):
    """월말 유니버스 + 신호 열."""
    import study
    p = study.load(min_mcap=min_mcap)
    p["BCD"] = p[["LB", "LC", "LD"]].mean(axis=1)
    m = mats()
    key = list(zip(p["ym"], p["code"]))
    gap = m["GAP"].stack()
    tr = m["TR"].stack()
    p["gap"] = gap.reindex(key).values
    p["trend"] = tr.reindex(key).values.astype(float)
    g = p.groupby("ym")
    p["mom_rank"] = g["mom12_1"].rank(pct=True)
    p["bcd_rank"] = g["BCD"].rank(pct=True)
    p["bcd_top"] = g["BCD"].rank(ascending=False, method="first") <= 50
    # 직전 달 추세 상태 → '새 추세 시작' 사건
    prev = m["TR"].shift(1).stack()
    p["trend_prev"] = prev.reindex(list(zip(p["ym"], p["code"]))).values.astype(float)
    return p


SIGNALS = {
    "유니버스 전체":        lambda p: pd.Series(True, index=p.index),
    "200일선 위·상승(상태)": lambda p: p["trend"] == 1,
    "새 추세 시작(200일선 돌파)": lambda p: (p["trend"] == 1) & (p["trend_prev"] == 0),
    "52주 고가 5% 이내":    lambda p: p["near52"] >= 0.95,
    "12-1 모멘텀 상위 10%":  lambda p: p["mom_rank"] >= 0.9,
    "재무 BCD 상위 50":     lambda p: p["bcd_top"],
    "재무 BCD 상위 20% + 추세": lambda p: (p["bcd_rank"] >= 0.8) & (p["trend"] == 1),
}
