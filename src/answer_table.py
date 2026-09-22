# -*- coding: utf-8 -*-
"""핵심 질문 답: '10만원으로 시작해 1년간 해당 기법을 쓰면 얼마가 되는가'.

각 연도마다 자금을 10만원으로 리셋해 독립적으로 시뮬레이션한다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import load_prices, simulate, stats
from strategies_daily import build_all, load_cand
from hourly_strategies import prepare, orb, vwap_pullback, vwap_reversion
from benchmarks import index_series

YEARS = [("2024년", "2024-01-02", "2024-12-30"),
         ("2025년", "2025-01-02", "2025-12-30"),
         ("2026년(9월까지)", "2026-01-02", "2026-09-21")]
INIT = 100_000

def cash_yearly(slots=3, universe="RVOL급증"):
    px = load_prices()
    c = load_cand(universe, topn=20)
    rows = []
    for name, sig in build_all(c).items():
        r = {"기법": name}
        for ylab, s0, s1 in YEARS:
            res = simulate(sig, px, slots=slots, start=s0, end=s1, name=name)
            st = stats(res)
            r[ylab] = st.get("최종자산", INIT) if st else INIT
            r[f"_거래수_{ylab}"] = st.get("거래수", 0) if st else 0
        rows.append(r)
    # 60분봉 기법: 비율기반(상위3 동일비중)으로 환산
    t = prepare(universe, topn=20)
    hv = {"H1.ORB 개장60분 돌파": orb(t), "H2.ORB+레인지저가 손절": orb(t, stop_mode="range"),
          "H3.ORB+ATR손절+10R(논문식)": orb(t, stop_mode="atr", target_R=10),
          "H5.VWAP 눌림목": vwap_pullback(t), "H6.VWAP -3% 역추세": vwap_reversion(t)}
    for name, f in hv.items():
        r = {"기법": name}
        for ylab, s0, s1 in YEARS:
            g = f[f["date"].between(s0, s1)].sort_values(["date", "rank"]).groupby("date").head(slots)
            daily = g.groupby("date")["net_ret"].mean()
            r[ylab] = round(INIT * (1 + daily).prod()) if len(daily) else INIT
            r[f"_거래수_{ylab}"] = len(g)
        rows.append(r)
    # 벤치마크
    for sym, nm in (("KOSPI", "[벤치] KOSPI 지수 보유"), ("KOSDAQ", "[벤치] KOSDAQ 지수 보유")):
        s = index_series(sym); r = {"기법": nm}
        for ylab, s0, s1 in YEARS:
            w = s[(s.index >= s0) & (s.index <= s1)]
            r[ylab] = round(INIT * w.iloc[-1] / w.iloc[0]); r[f"_거래수_{ylab}"] = 1
        rows.append(r)
    d = pd.DataFrame(rows)
    d["3년합산(복리)"] = (d["2024년"]/INIT * d["2025년"]/INIT * d["2026년(9월까지)"]/INIT * INIT).round()
    return d.sort_values("3년합산(복리)", ascending=False)

if __name__ == "__main__":
    uni = sys.argv[1] if len(sys.argv) > 1 else "RVOL급증"
    d = cash_yearly(slots=3, universe=uni)
    d.to_csv(os.path.join(RESULTS, f"answer_{uni}.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220, "display.unicode.east_asian_width", True)
    show = d[["기법", "2024년", "2025년", "2026년(9월까지)", "3년합산(복리)"]]
    print(f"■ 유니버스={uni} / 매일 3종목 분산 / 매년 10만원으로 리셋")
    print(show.to_string(index=False, float_format=lambda v: f"{v:,.0f}"))
