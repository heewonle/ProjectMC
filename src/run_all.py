# -*- coding: utf-8 -*-
"""전체 백테스트 실행: (1) 비율기반 엣지 측정 (2) 10만원 현실 시뮬레이션."""
import os, sys, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import load_prices, simulate, stats, INIT_CASH
from engine_ratio import trade_returns, portfolio, summarize
from strategies_daily import build_all, load_cand, UNIVERSES

START, END = "2024-01-02", "2026-09-21"
YEARS = [("2024", "2024-01-02", "2024-12-30"),
         ("2025", "2025-01-02", "2025-12-30"),
         ("2026YTD", "2026-01-02", "2026-09-21")]

def run_ratio(px, topn=10):
    rows = []
    for uni in UNIVERSES:
        c = load_cand(uni, topn=20)
        for name, sig in build_all(c).items():
            tr = trade_returns(sig, px)
            tr = tr[tr["date"].between(START, END)]
            if len(tr) < 30:
                continue
            base = dict(유니버스=uni, 전략=name, 체결수=len(tr),
                        신호수=len(sig[sig.date.between(START, END)]))
            for tag, col in (("비용前", "gross_ret"), ("비용後", "net_ret")):
                eq, d, n = portfolio(tr, topn=topn, col=col, start=START, end=END)
                s = summarize(eq, d, n, name)
                rows.append({**base, "비용": tag, **{k: v for k, v in s.items() if k != "전략"}})
            # 연도별 (비용후)
            for ylab, s0, s1 in YEARS:
                eq, d, n = portfolio(tr, topn=topn, col="net_ret", start=s0, end=s1)
                if len(eq) == 0: continue
                s = summarize(eq, d, n, name)
                rows.append({**base, "비용": f"비용後/{ylab}", **{k: v for k, v in s.items() if k != "전략"}})
            # 1회 매매 통계
            rows[-1]["_"] = None
    return pd.DataFrame(rows)

def run_cash(px, slots_list=(1, 3)):
    rows = []
    for uni in UNIVERSES:
        c = load_cand(uni, topn=20)
        S = build_all(c)
        for slots in slots_list:
            for name, sig in S.items():
                r = simulate(sig, px, slots=slots, start=START, end=END, name=name)
                st = stats(r)
                if not st: continue
                st.update(유니버스=uni, 분산=f"{slots}종목")
                rows.append(st)
    return pd.DataFrame(rows)

def main():
    px = load_prices()
    print("[1/2] 비율기반 엣지 측정 …", flush=True)
    dr = run_ratio(px)
    dr.to_csv(os.path.join(RESULTS, "ratio_results.csv"), index=False, encoding="utf-8-sig")
    print("[2/2] 10만원 현실 시뮬레이션 …", flush=True)
    dc = run_cash(px)
    dc.to_csv(os.path.join(RESULTS, "cash_results.csv"), index=False, encoding="utf-8-sig")
    print("saved ->", RESULTS)
    return dr, dc

if __name__ == "__main__":
    main()
