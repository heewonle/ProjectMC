# -*- coding: utf-8 -*-
"""금요일 효과의 거래 가능성 검정 (2015~2026).

run_friday.py에서 확인된 것
  · 금요일 종가 매수 → 월요일 시가 매도 = +0.70%/건 (t=13.5), 11/12개년 재현
  · 꼬리 효과가 아니다 — 중앙값도 +0.17%(다른 요일 0.00%), 1% 절단 후에도 유지
  · 표본 구성(당일등락·RVOL·거래대금·주가)은 요일 간 거의 동일 → 선정 편향 아님
  · 전 종목으로 보면 주말 갭은 오히려 평일보다 작다(비율 0.50) → 단순 경과시간 효과 아님
    거래대금이 커질수록 비율이 1.0에 수렴하고, 거래량 급증 종목에서만 3배가 된다

이 절은 그 효과가 실제로 돈이 되는지를 본다.
  · 매수·매도 모두 동시호가 → 스프레드 0 (§4.10)
  · 상한가 마감 종목은 매수 불가 → 제외
  · 주 1회 매매이므로 회전율이 낮아 비용 부담이 작다
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
from run_friday import rvol_panel, tstat
from run_regime import load_clean
from benchmarks import index_series


def net_ret(entry, exit_, year, slip=0.0):
    tax = pd.Series(year).map(TAX).fillna(0.0020).values
    buy = np.asarray(entry, float) * (1 + slip) * (1 + FEE_BUY)
    sell = np.asarray(exit_, float) * (1 - slip) * (1 - FEE_SELL - tax)
    return sell / buy - 1


def run(cf, dow, exit_col, topn, slip):
    x = cf[cf["buy_dow"] == dow] if dow else cf
    x = x.sort_values(["date", "rk"]).groupby("date").head(topn)
    r = net_ret(x["close"], x[exit_col], x["date"].dt.year, slip)
    x = x.assign(net=r)
    return x.groupby("date")["net"].mean()


def main():
    d = load_clean()
    c = rvol_panel(d.copy())
    cf = c[~c["limit_up_close"]].copy()
    ks = index_series("KOSPI", start="20141201")
    kyr = ks.groupby(ks.index.year).agg(["first", "last"])
    kyr["KOSPI"] = kyr["last"] / kyr["first"] - 1
    pd.set_option("display.width", 230, "display.unicode.east_asian_width", True)

    # ── 1. 청산 시점 비교 ────────────────────────────────────────────
    print("=" * 78)
    print("■ G1. 금요일 종가 매수 — 언제 파는 것이 나은가 (상위10, 잔여마찰 0)")
    print("=" * 78)
    rows = []
    for lab, col in (("월요일 시가", "n_open"), ("월요일 종가", "n_close")):
        for dow in ("금", None):
            s = run(cf, dow, col, 10, 0.0)
            rows.append(dict(매수=("금요일만" if dow else "매일(대조)"), 청산=lab,
                             매매횟수=len(s), 평균=s.mean(), 중앙=s.median(),
                             t값=tstat(s), 누적=(1 + s).prod() - 1))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

    # ── 2. 잔여마찰 민감도 ──────────────────────────────────────────
    print()
    print("=" * 78)
    print("■ G2. 잔여마찰 민감도 — 금요일 종가 → 월요일 시가")
    print("=" * 78)
    rows = []
    for slip in (0.0, 0.0005, 0.001, 0.002, 0.003):
        s = run(cf, "금", "n_open", 10, slip)
        rows.append(dict(잔여마찰=f"{slip*100:.2f}%", 평균=s.mean(), t값=tstat(s),
                         누적=(1 + s).prod() - 1,
                         연환산=(1 + s).prod() ** (52 / len(s)) - 1))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print("  주 1회 매매라 회전율이 낮다 → 같은 마찰이라도 연간 부담이 1/5 수준이다.")

    # ── 3. 연도별 ────────────────────────────────────────────────────
    print()
    print("=" * 78)
    print("■ G3. 연도별 — 금요일 종가 매수 → 월요일 시가 매도 (잔여마찰 0.05%)")
    print("=" * 78)
    s = run(cf, "금", "n_open", 10, 0.0005)
    rows = []
    for y, g in s.groupby(s.index.year):
        rows.append(dict(연도=y, KOSPI=kyr["KOSPI"].get(y, np.nan), 매매=len(g),
                         평균=g.mean(), t값=tstat(g), 연수익=(1 + g).prod() - 1,
                         최저=g.min(), 최고=g.max()))
    t = pd.DataFrame(rows).set_index("연도")
    print(t.to_string(float_format=lambda v: f"{v:+.4f}"))
    print(f"  연수익 양수: {(t['연수익']>0).sum()}/{len(t)}개년 | "
          f"평균 연수익 {t['연수익'].mean():+.2%} | 중앙 {t['연수익'].median():+.2%}")
    t.to_csv(os.path.join(RESULTS, "friday_trade_yearly.csv"), encoding="utf-8-sig")

    # ── 4. 10만원 현실 제약 ─────────────────────────────────────────
    print()
    print("=" * 78)
    print("■ G4. 10만원 계좌 — 분산 종목수를 줄이면 어떻게 되는가")
    print("=" * 78)
    rows = []
    for n in (1, 3, 5, 10, 20):
        s = run(cf, "금", "n_open", n, 0.0005)
        rows.append(dict(분산종목=n, 평균=s.mean(), 표준편차=s.std(), t값=tstat(s),
                         누적=(1 + s).prod() - 1,
                         연환산=(1 + s).prod() ** (52 / len(s)) - 1,
                         MDD=((1 + s).cumprod() / (1 + s).cumprod().cummax() - 1).min()))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print("  10만원으로는 주가 중앙값 7,500원 기준 3~10종목이 현실적 한계다.")
    t.to_csv(os.path.join(RESULTS, "friday_trade_slots.csv"), encoding="utf-8-sig")

    # ── 5. RVOL 강도와의 상호작용 ───────────────────────────────────
    print()
    print("=" * 78)
    print("■ G5. 효과의 원천 — RVOL 강도가 셀수록 금요일 프리미엄이 커지는가")
    print("=" * 78)
    cf["RVOL구간"] = pd.qcut(cf["rvol"], 5,
                             labels=["Q1(낮음)", "Q2", "Q3", "Q4", "Q5(높음)"])
    rows = []
    for q, g in cf.groupby("RVOL구간", observed=True):
        fri = g[g["buy_dow"] == "금"]["on"]
        oth = g[g["buy_dow"] != "금"]["on"]
        rows.append(dict(RVOL구간=q, 금요일=fri.mean(), 그외=oth.mean(),
                         차이=fri.mean() - oth.mean(), 배수=fri.mean() / oth.mean(),
                         금건수=len(fri)))
    t = pd.DataFrame(rows).set_index("RVOL구간")
    print(t.to_string(float_format=lambda v: f"{v:+.4f}"))
    t.to_csv(os.path.join(RESULTS, "friday_rvol_interaction.csv"), encoding="utf-8-sig")
    return cf


if __name__ == "__main__":
    main()
