# -*- coding: utf-8 -*-
"""금요일 효과 전진분석 (walk-forward) — 실시간으로 발견 가능했는가.

§4.11의 결과는 12년 전 구간을 한 번에 본 사후 검정이다. 실거래 판단에 쓰려면
"매년 그 시점까지의 데이터만 보고 규칙을 정했다면 다음 해에 돈을 벌었겠는가"를
물어야 한다.

세 가지를 비교한다.
  WF-0 고정규칙   : 금요일·상위10을 처음부터 끝까지 고정 (적합 없음, 사후 지식 사용)
  WF-A 파라미터만 : 요일은 금요일로 고정하고 종목수만 매년 재적합
  WF-B 요일까지   : **요일 선택 자체를 매년 재적합.** 5개 요일 × 종목수 격자에서
                    그 시점까지 가장 좋았던 조합을 골라 다음 해에 적용한다.
                    금요일 효과가 사후적으로 고른 것이라면 여기서 드러난다.

선택 기준은 평균수익률이 아니라 t값으로 한다 — 표본이 적은 조합이 우연히 큰
평균을 내는 것을 막기 위해서다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
from run_regime import load_clean
from run_friday_final import panel
from run_closure import market_calendar
from run_friday import tstat
from benchmarks import index_series

DOWS = ("월", "화", "수", "목", "금")
TOPNS = (3, 5, 10, 15, 20)
SLIP = 0.0005
TRAIN_MIN = 3            # 최소 학습 연수
OOS_START = 2018         # 2015~2017 학습 후 2018부터 표본외


def series(c, dow, topn, slip=SLIP):
    """(요일, 종목수) 조합의 주별 순수익률 시계열."""
    x = c[c["buy_dow"] == dow].sort_values(["date", "rk"]).groupby("date").head(topn)
    tax = x["date"].dt.year.map(TAX).fillna(0.0020).values
    buy = x["close"].values * (1 + slip) * (1 + FEE_BUY)
    sell = x["n_open"].values * (1 - slip) * (1 - FEE_SELL - tax)
    return x.assign(net=sell / buy - 1).groupby("date")["net"].mean()


def build_grid(c):
    return {(d, n): series(c, d, n) for d in DOWS for n in TOPNS}


def walk(grid, mode, years):
    """매년 학습구간에서 조합을 고르고 다음 해에 적용."""
    picks, oos = [], []
    for y in years:
        cands = [(d, n) for d, n in grid
                 if (mode == "B" or d == "금")]
        best, best_t = None, -np.inf
        for key in cands:
            s = grid[key]
            tr = s[s.index.year < y]
            if len(tr) < TRAIN_MIN * 40:
                continue
            t = tstat(tr)
            if np.isfinite(t) and t > best_t:
                best, best_t = key, t
        if best is None:
            continue
        s = grid[best]
        te = s[s.index.year == y]
        if len(te) == 0:
            continue
        picks.append(dict(연도=y, 선택요일=best[0], 선택종목수=best[1],
                          학습t=best_t, 표본외_평균=te.mean(),
                          표본외_연수익=(1 + te).prod() - 1, 매매=len(te)))
        oos.append(te)
    return pd.DataFrame(picks), pd.concat(oos) if oos else pd.Series(dtype=float)


def main():
    d0 = load_clean()
    c = panel(d0)
    grid = build_grid(c)
    years = list(range(OOS_START, 2027))
    ks = index_series("KOSPI", start="20141201")
    kyr = ks.groupby(ks.index.year).agg(["first", "last"])
    kyr["KOSPI"] = kyr["last"] / kyr["first"] - 1
    pd.set_option("display.width", 230, "display.unicode.east_asian_width", True)
    fm = lambda v: f"{v:+.4f}"

    # WF-0 고정규칙 (사후 지식)
    s0 = grid[("금", 10)]
    s0o = s0[s0.index.year >= OOS_START]

    pa, sa = walk(grid, "A", years)
    pb, sb = walk(grid, "B", years)

    print("=" * 78)
    print("■ WF-B 엄격 전진분석 — 요일 선택까지 매년 재적합")
    print("=" * 78)
    pb2 = pb.copy()
    pb2["KOSPI"] = pb2["연도"].map(kyr["KOSPI"])
    print(pb2.to_string(index=False, float_format=fm))
    fri = (pb["선택요일"] == "금").sum()
    print(f"\n  학습구간이 '금요일'을 고른 해: {fri}/{len(pb)}")
    print(f"  표본외 연수익 양수: {(pb['표본외_연수익']>0).sum()}/{len(pb)}개년")

    print()
    print("=" * 78)
    print("■ 세 방식 비교 (2018~2026 표본외)")
    print("=" * 78)
    rows = []
    for lab, s in (("WF-0 고정규칙(금·상위10, 적합 없음)", s0o),
                   ("WF-A 종목수만 재적합", sa),
                   ("WF-B 요일까지 재적합", sb)):
        rows.append(dict(방식=lab, 매매=len(s), 평균=s.mean(), 중앙=s.median(),
                         t값=tstat(s), 승률=(s > 0).mean(),
                         누적=(1 + s).prod() - 1,
                         연환산=(1 + s).prod() ** (52 / len(s)) - 1,
                         MDD=((1 + s).cumprod() / (1 + s).cumprod().cummax() - 1).min()))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=fm))
    t.to_csv(os.path.join(RESULTS, "walkforward_summary.csv"),
             index=False, encoding="utf-8-sig")
    pb.to_csv(os.path.join(RESULTS, "walkforward_picks.csv"),
              index=False, encoding="utf-8-sig")

    print()
    print("=" * 78)
    print("■ 연도별 표본외 수익 (WF-B) vs KOSPI")
    print("=" * 78)
    rows = []
    for y, g in sb.groupby(sb.index.year):
        rows.append(dict(연도=y, 매매=len(g), 평균=g.mean(), 승률=(g > 0).mean(),
                         연수익=(1 + g).prod() - 1, KOSPI=kyr["KOSPI"].get(y, np.nan)))
    ty = pd.DataFrame(rows).set_index("연도")
    print(ty.to_string(float_format=fm))
    print(f"  전략 평균 {ty['연수익'].mean():+.1%} | KOSPI 평균 {ty['KOSPI'].mean():+.1%}")
    print(f"  전략이 KOSPI를 이긴 해: {(ty['연수익']>ty['KOSPI']).sum()}/{len(ty)}")
    ty.to_csv(os.path.join(RESULTS, "walkforward_yearly.csv"), encoding="utf-8-sig")

    # 격자 전체 t값 (과적합 진단)
    print()
    print("=" * 78)
    print("■ 파라미터 격자 t값 — 봉우리가 평평한가 뾰족한가 (전 구간)")
    print("=" * 78)
    m = pd.DataFrame({n: {d: tstat(grid[(d, n)]) for d in DOWS} for n in TOPNS})
    m.index.name = "매수요일"; m.columns.name = "종목수"
    print(m.to_string(float_format=lambda v: f"{v:+.2f}"))
    m.to_csv(os.path.join(RESULTS, "walkforward_grid.csv"), encoding="utf-8-sig")
    return pb, sb


if __name__ == "__main__":
    main()
