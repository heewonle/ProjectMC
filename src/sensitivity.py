# -*- coding: utf-8 -*-
"""거래비용(슬리피지) 민감도 + 연도별 분해."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import load_prices
from engine_ratio import trade_returns, portfolio, summarize
from strategies_daily import build_all, load_cand

START, END = "2024-01-02", "2026-09-21"
YEARS = [("2024", "2024-01-02", "2024-12-30"),
         ("2025", "2025-01-02", "2025-12-30"),
         ("2026YTD", "2026-01-02", "2026-09-21")]
PICK = ["D2.종가베팅(오버나이트)", "D3.급등주 종가베팅", "D1.시가매수-종가매도(장중)",
        "A1.변동성돌파 K=0.5", "A4.전일고가 돌파", "B1.갭상승 추격(2~10%)",
        "C1.전일 급등주 추격(+15%↑)"]

def main():
    px = load_prices()
    rows, yrows = [], []
    for uni in ("RVOL급증", "거래대금상위"):
        c = load_cand(uni, topn=20)
        S = build_all(c)
        for name in PICK:
            sig = S[name]
            for slip in (0.0, 0.0005, 0.001, 0.002, 0.003):
                tr = trade_returns(sig, px, slip=slip)
                tr = tr[tr["date"].between(START, END)]
                if len(tr) < 30: continue
                eq, d, n = portfolio(tr, topn=10, col="net_ret", start=START, end=END)
                rows.append(dict(유니버스=uni, 전략=name, 슬리피지=f"{slip*100:.2f}%",
                                 최종자산=round(eq.iloc[-1]), 일평균=d.mean(),
                                 총수익률=eq.iloc[-1]/100000-1))
            tr = trade_returns(sig, px)
            tr = tr[tr["date"].between(START, END)]
            for ylab, s0, s1 in YEARS:
                eq, d, n = portfolio(tr, topn=10, col="net_ret", start=s0, end=s1)
                if len(eq) == 0: continue
                yrows.append(dict(유니버스=uni, 전략=name, 연도=ylab,
                                  연수익률=eq.iloc[-1]/100000-1, 일평균=d.mean(),
                                  MDD=(eq/eq.cummax()-1).min(), 매매일=len(eq)))
    ds = pd.DataFrame(rows); dy = pd.DataFrame(yrows)
    ds.to_csv(os.path.join(RESULTS, "sensitivity_slippage.csv"), index=False, encoding="utf-8-sig")
    dy.to_csv(os.path.join(RESULTS, "yearly_breakdown.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220, "display.unicode.east_asian_width", True)
    print("■ 슬리피지 민감도 (RVOL급증, 상위10 동일비중, 10만원 시작)")
    p = ds[ds.유니버스=="RVOL급증"].pivot_table(index="전략", columns="슬리피지", values="최종자산")
    print(p.to_string(float_format=lambda v: f"{v:,.0f}"))
    print("\n■ 연도별 수익률 (비용 후)")
    q = dy.pivot_table(index=["유니버스","전략"], columns="연도", values="연수익률")
    print(q.to_string(float_format=lambda v: f"{v:+.1%}"))
    return ds, dy

if __name__ == "__main__":
    main()
