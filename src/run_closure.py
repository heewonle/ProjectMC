# -*- coding: utf-8 -*-
"""'금요일 효과'의 정체 — 휴장 기간 프리미엄 (2015~2026).

run_causal.py의 결과가 §4.11의 해석을 뒤집었다.

  · 오버나이트 수익률 = -0.026% + **0.252%/휴장일** (절편 t=-0.92 무의미, 기울기 t=13.9)
  · 휴장일수를 통제하면 금요일 더미는 오히려 **음수**다 (다른 요일이 +0.21~0.35%p 높다)
  · 연휴 전날(금요일 아님)의 2일·4일·5일 갭도 같거나 더 크다

즉 **금요일이 특별한 게 아니라 '장이 닫혀 있는 달력일수'가 전부다.**
금요일이 커 보인 이유는 주말이 3일이기 때문이고, 그게 유일한 이유다.

이 절은 그 해석에서 나오는 자연스러운 일반화를 검정한다.
  **"휴장이 긴 날의 종가에 산다"** — 금요일뿐 아니라 연휴 전날도 포함한다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
from run_friday_final import panel
from run_regime import load_clean
from run_friday import tstat
from benchmarks import index_series

SLIP = 0.0005


def net(x, slip=SLIP):
    tax = x["date"].dt.year.map(TAX).fillna(0.0020).values
    buy = x["close"].values * (1 + slip) * (1 + FEE_BUY)
    sell = x["n_open"].values * (1 - slip) * (1 - FEE_SELL - tax)
    return sell / buy - 1


def strat(c, min_days, topn=10, slip=SLIP):
    """휴장일수가 min_days 이상인 날의 종가에 매수."""
    x = c[c["mkt_days"] >= min_days].sort_values(["date", "rk"]).groupby("date").head(topn)
    return x.assign(net=net(x, slip)).groupby("date")["net"].mean()


def summ(s, lab):
    n_yr = (s.index[-1] - s.index[0]).days / 365.25
    return dict(전략=lab, 매매횟수=len(s), 연평균횟수=len(s) / n_yr,
                평균=s.mean(), 중앙=s.median(), t값=tstat(s), 승률=(s > 0).mean(),
                누적=(1 + s).prod() - 1,
                연환산=(1 + s).prod() ** (1 / n_yr) - 1,
                MDD=((1 + s).cumprod() / (1 + s).cumprod().cummax() - 1).min())


def market_calendar(d):
    """시장 전체 거래일 달력 기준 '실제 휴장일수'.

    종목별 날짜 차이(hold_days)를 그대로 쓰면, 시장은 열렸는데 그 종목만
    거래가 없던 날(거래정지·무거래)이 '긴 휴장'으로 둔갑한다. 그런 건들은
    재개 시 큰 점프를 동반해 결과를 완전히 왜곡한다(평균 +4.7% vs +0.44%).
    """
    cal = pd.Index(sorted(d["date"].unique()))
    nxt = pd.Series(cal[1:], index=cal[:-1])
    return pd.Series({k: (v - k).days for k, v in nxt.items()})


def main():
    d0 = load_clean()
    c = panel(d0)
    pd.set_option("display.width", 240, "display.unicode.east_asian_width", True)
    fm = lambda v: f"{v:+.4f}"

    print("=" * 78)
    print("■ 1. 휴장일수별 분포 — 어떤 날들이 있는가")
    print("=" * 78)
    t = c.groupby("mkt_days").agg(건수=("on", "size"), 거래일수=("date", "nunique"),
                                   평균=("on", "mean"), 일수당=("on", "mean"))
    t["일수당"] = t["평균"] / t.index
    t["금요일비중"] = c.groupby("mkt_days")["buy_dow"].apply(lambda s: (s == "금").mean())
    print(t.to_string(float_format=fm))

    print()
    print("=" * 78)
    print("■ 2. 전략 비교 — '금요일만' vs '휴장 2일 이상' vs '휴장 3일 이상'")
    print("=" * 78)
    rows = []
    fri = c[c["buy_dow"] == "금"].sort_values(["date", "rk"]).groupby("date").head(10)
    rows.append(summ(fri.assign(net=net(fri)).groupby("date")["net"].mean(), "금요일만 (기존)"))
    for md in (2, 3, 4):
        rows.append(summ(strat(c, md), f"휴장 {md}일 이상"))
    t2 = pd.DataFrame(rows)
    print(t2.to_string(index=False, float_format=fm))
    t2.to_csv(os.path.join(RESULTS, "closure_strategies.csv"),
              index=False, encoding="utf-8-sig")

    print()
    print("=" * 78)
    print("■ 3. '휴장 2일 이상' 전략의 구성 — 금요일이 아닌 날이 얼마나 되는가")
    print("=" * 78)
    x = c[c["mkt_days"] >= 2].sort_values(["date", "rk"]).groupby("date").head(10)
    byd = x.groupby("buy_dow").agg(거래일=("date", "nunique"), 건수=("on", "size"),
                                   평균휴장=("mkt_days", "mean"), 오버나이트=("on", "mean"))
    print(byd.reindex(["월", "화", "수", "목", "금"]).to_string(float_format=fm))
    nf = x[x["buy_dow"] != "금"]["date"].nunique()
    print(f"  금요일이 아닌 매매일: {nf}일 / 전체 {x['date'].nunique()}일 "
          f"({nf/x['date'].nunique():.1%})")

    print()
    print("=" * 78)
    print("■ 4. 연도별 — 휴장 2일 이상 전략")
    print("=" * 78)
    s = strat(c, 2)
    ks = index_series("KOSPI", start="20141201")
    kyr = ks.groupby(ks.index.year).agg(["first", "last"])
    kyr["KOSPI"] = kyr["last"] / kyr["first"] - 1
    rows = []
    for y, g in s.groupby(s.index.year):
        rows.append(dict(연도=y, 매매=len(g), 평균=g.mean(), 승률=(g > 0).mean(),
                         연수익=(1 + g).prod() - 1, KOSPI=kyr["KOSPI"].get(y, np.nan)))
    ty = pd.DataFrame(rows).set_index("연도")
    print(ty.to_string(float_format=fm))
    print(f"  양수 {(ty['연수익']>0).sum()}/{len(ty)}개년 | 평균 {ty['연수익'].mean():+.1%}")
    ty.to_csv(os.path.join(RESULTS, "closure_yearly.csv"), encoding="utf-8-sig")

    print()
    print("=" * 78)
    print("■ 5. 마찰 민감도 비교")
    print("=" * 78)
    rows = []
    for slip in (0.0, 0.0005, 0.001, 0.002, 0.003):
        f2 = c[c["buy_dow"] == "금"].sort_values(["date", "rk"]).groupby("date").head(10)
        sf = f2.assign(net=net(f2, slip)).groupby("date")["net"].mean()
        sc = strat(c, 2, slip=slip)
        rows.append(dict(잔여마찰=f"{slip*100:.2f}%",
                         금요일_연환산=(1 + sf).prod() ** (52 / len(sf)) - 1,
                         휴장2일_연환산=(1 + sc).prod() ** (1 / 11.72) - 1,
                         금요일t=tstat(sf), 휴장2일t=tstat(sc)))
    print(pd.DataFrame(rows).to_string(index=False, float_format=fm))
    return c


if __name__ == "__main__":
    main()
