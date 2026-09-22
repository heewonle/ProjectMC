# -*- coding: utf-8 -*-
"""60분봉 장중 분석 실행: 시간대별 수익 분해 + ORB/VWAP 기법 검증."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, INTERIM
from hourly_strategies import prepare, orb, vwap_pullback, vwap_reversion
from engine_ratio import portfolio, summarize

START, END = "2024-01-02", "2026-09-21"
BARNM = {0: "09-10시", 1: "10-11시", 2: "11-12시", 3: "12-13시", 4: "13-14시", 5: "14-15시"}

def timeofday(t):
    """시간대별 바 수익률 (해당 시간 보유 시 수익)."""
    x = t[t["bar"].between(0, 5)].copy()
    x["bar_ret"] = x["close"] / x["open"] - 1
    r = x.groupby("bar")["bar_ret"].agg(["mean", "median", "std", "size"])
    r["t"] = r["mean"] / r["std"] * np.sqrt(r["size"])
    r.index = r.index.map(BARNM)
    # 시가 대비 누적 (09시 시가=0)
    first_open = x[x.bar == 0].set_index(["code", "date"])["open"]
    x = x.join(first_open.rename("d_first"), on=["code", "date"])
    x["cum"] = x["close"] / x["d_first"] - 1
    cum = x.groupby("bar")["cum"].mean()
    cum.index = cum.index.map(BARNM)
    r["누적(시가대비)"] = cum
    return r

def run(universe):
    t = prepare(universe, topn=20)
    out = {}
    tod = timeofday(t)
    variants = {
        "H1.ORB 개장60분 돌파(무손절)": dict(stop_mode=None),
        "H2.ORB + 레인지저가 손절": dict(stop_mode="range"),
        "H3.ORB + ATR손절 + 10R목표(논문식)": dict(stop_mode="atr", target_R=10),
        "H4.ORB + ATR손절 + 3R목표": dict(stop_mode="atr", target_R=3),
    }
    res = {}
    for nm, kw in variants.items():
        f = orb(t, **kw)
        if len(f): res[nm] = f
    f = vwap_pullback(t)
    if len(f): res["H5.VWAP 눌림목 매수"] = f
    f = vwap_reversion(t, dev=0.03)
    if len(f): res["H6.VWAP -3% 이탈 역추세"] = f
    return tod, res

def main():
    rows = []
    for uni in ("RVOL급증", "거래대금상위"):
        tod, res = run(uni)
        tod.to_csv(os.path.join(RESULTS, f"timeofday_{uni}.csv"), encoding="utf-8-sig")
        pd.set_option("display.width", 200, "display.unicode.east_asian_width", True)
        print(f"\n■ 시간대별 평균 수익률 — {uni}")
        print(tod.to_string(float_format=lambda v: f"{v:+.5f}"))
        print(f"\n■ 장중 기법 — {uni}")
        sub = []
        for nm, f in res.items():
            f = f[f["date"].between(START, END)]
            for tag, col in (("비용前", "gross_ret"), ("비용後", "net_ret")):
                eq, d, n = portfolio(f, topn=10, col=col, start=START, end=END)
                s = summarize(eq, d, n, nm)
                s.update(유니버스=uni, 비용=tag, 체결수=len(f),
                         체결률=len(f) / f["date"].nunique() if f["date"].nunique() else 0)
                rows.append(s); sub.append(s)
        ds = pd.DataFrame(sub)
        p = ds.pivot_table(index="전략", columns="비용", values=["일평균수익률", "최종자산"])
        p.columns = [f"{a}|{b}" for a, b in p.columns]
        print(p.to_string(float_format=lambda v: f"{v:,.5f}"))
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "hourly_results.csv"),
                              index=False, encoding="utf-8-sig")

if __name__ == "__main__":
    main()
