# -*- coding: utf-8 -*-
"""혼합 연구용 월 수익 흐름 (결과월 기준, 비용 후).

  KOSPI        코스피 가격지수 월 수익 (지수 ETF 대용 — §한계: 배당 미포함)
  재무모델      FUNDAMENTAL.md 최종: BCD 상위 50, 분기 명단, 코스피<200일선이면 주식 50% (일별 시뮬→월)
  재무모델(국면X) 같은 명단, 국면 관리 없이 항상 100%
  재무+추세6M   TREND_HOLDING.md: 재무 상위20%+200일선 추세 종목을 매달 사서 6개월 보유(겹침)
"""
import os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
for p in (SRC, os.path.join(SRC, "fundamental"), os.path.join(SRC, "holding")):
    if p not in sys.path:
        sys.path.insert(0, p)
from common import INTERIM, RESULTS     # noqa: E402

OUT = os.path.join(RESULTS, "mix")
os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join(INTERIM, "mix_streams_v2.parquet")


def build():
    if os.path.exists(CACHE):
        return pd.read_parquet(CACHE)
    import study, risk, robustness as rb
    import horizon, data as D
    p = study.load()
    sectors = p.set_index(["ym", "code"])["sector"].to_dict()
    px, cal = risk.daily_matrix()
    k = risk.kospi_daily(cal)
    first = pd.Series(cal, index=cal).groupby(cal.to_period("M")).max()[p["ym"].min()]
    last = cal[cal <= pd.Timestamp("2026-08-31")][-1]
    study.N_HOLD_RISK = 50
    picks = rb.model_picks(p, 50, months={4, 5, 8, 11})
    import dividends
    from benchmarks import index_series
    DY = dividends.load()
    # 일별 배당: 배당락 월의 마지막 거래일에 얹는다(12월 결산배당의 배당락은 연말 직전 거래일)
    last_day = pd.Series(cal, index=cal).groupby(cal.to_period("M")).max()
    div_d = DY.copy()
    div_d.index = [last_day.get(ym, pd.NaT) for ym in DY.index]
    div_d = div_d[div_d.index.notna()]
    out = {}
    for name, reg in (("재무모델", True), ("재무모델(국면X)", False)):
        for tr, dv in (("", None), (" TR", div_d)):
            nav = risk.simulate(picks, sectors, px, cal, k, regime=reg, start=first, end=last, div=dv)
            out[name + tr] = nav.groupby(nav.index.to_period("M")).last().pct_change()
    kk = k.loc[first:last]
    out["KOSPI"] = kk.groupby(kk.index.to_period("M")).last().pct_change()
    # 지수 총수익: 네이버 KODEX 200(069500) 일봉은 분배금이 반영돼 KODEX 200TR(278530)과
    # 해마다 0.1~0.4%p 안에서 같다(2018~2026 대조). 2015 년부터 있어 전 구간을 덮는다. 운용보수 포함.
    e = index_series("069500", start="20150101").loc[first:last]
    out["KOSPI200 TR"] = e.groupby(e.index.to_period("M")).last().pct_change()
    m = D.mats()
    q = D.entries()
    mask = (q["bcd_rank"] >= 0.8) & (q["trend"] == 1)
    for tr in ("", " TR"):
        mm = dict(m)
        if tr:
            mm["MR"] = m["MR"] + DY.reindex(index=m["MR"].index, columns=m["MR"].columns).fillna(0)
        r = horizon.jt(q, mm, 6, mask)["net"]
        r.index = r.index + 1                 # 구성월 → 결과월
        out["재무+추세6M" + tr] = r
    # 참고: 유니버스 동일가중(가격 / 총수익)
    uni = q.groupby("ym")["fwd"].mean()
    uni.index = uni.index + 1
    out["유니버스EW"] = uni
    dq = q[["ym", "code"]].copy()
    dq["dy"] = DY.stack().reindex(list(zip(dq["ym"] + 1, dq["code"]))).fillna(0).values
    ud = dq.groupby("ym")["dy"].mean()
    ud.index = ud.index + 1
    out["유니버스EW TR"] = uni + ud.reindex(uni.index).fillna(0)
    df = pd.DataFrame(out).dropna()
    df.index = df.index.astype(str)
    df.to_parquet(CACHE)
    return df


def load():
    df = build()
    df.index = pd.PeriodIndex(df.index, freq="M")
    return df


if __name__ == "__main__":
    d = load()
    print(d.index.min(), d.index.max(), len(d))
    print(d.corr().round(2))
    print(((1 + d).prod() ** (12 / len(d)) - 1).round(3))
