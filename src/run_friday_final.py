# -*- coding: utf-8 -*-
"""금요일 효과 — 최종 검정 (2015~2026).

전략 명세 (실행 가능한 형태로 확정)
  · 금요일 15:20 (종가 동시호가 직전), 유동성 조건을 만족하는 종목을
    '당일 거래대금 / 20일 평균 거래대금'(RVOL) 순으로 정렬
  · 상위 N종목을 종가 시장가(MOC)로 매수 — 단 상한가 마감 종목은 체결 불가라 제외
  · 월요일 시초가 시장가(MOO)로 매도
  · 매수·매도 모두 동시호가 → 스프레드 0 (§4.10). 잔여마찰만 가정한다.

선정 정보의 실행 가능성은 run_friday_intraday.py에서 확인했다.
60분봉으로 15:00까지의 거래대금만 써서 순위를 매겨도 결과가 유지된다
(2024~2026, 장중정보 +0.51%/t=3.90 vs 당일전체 +0.48%/t=3.46).
따라서 장기 구간에서는 당일 전체 거래대금을 대리변수로 쓴다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
from frictions import limit_up
from run_regime import load_clean, RVOL_WIN, MIN_PRICE, MIN_VAL, MIN_VALMA
from run_friday import tstat
from benchmarks import index_series

DOW = {0: "월", 1: "화", 2: "수", 3: "목", 4: "금"}


def market_calendar(d):
    """시장 전체 거래일 달력 기준 휴장일수 (§3 함정 6).

    종목별 날짜 차이를 그대로 쓰면 '시장은 열렸는데 그 종목만 거래가 없던 날'이
    긴 휴장으로 둔갑한다. 그런 건은 재개 시 큰 점프를 동반해 결과를 왜곡한다.
    """
    cal = pd.Index(sorted(d["date"].unique()))
    nxt = pd.Series(cal[1:], index=cal[:-1])
    return pd.Series({k: (v - k).days for k, v in nxt.items()})


def panel(d, topn=20):
    _mkt = market_calendar(d)
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean().shift(1))
    d["rvol"] = d["val"] / d["val_ma"]
    d["days_span"] = g["date"].transform(lambda s: (s - s.shift(RVOL_WIN)).dt.days)
    d["p_close"] = g["close"].shift(1)
    d["n_open"] = g["open"].shift(-1)
    d["n_date"] = g["date"].shift(-1)
    ok = (d["close"] >= MIN_PRICE) & (d["val"] >= MIN_VAL) & (d["val_ma"] >= MIN_VALMA) & \
         d["rvol"].notna() & (d["days_span"] <= 34) & d["n_open"].notna()
    c = d[ok].copy()
    c["rk"] = c.groupby("date")["rvol"].rank(ascending=False, method="first")
    c = c[c["rk"] <= topn].copy()
    c["hold_days"] = (c["n_date"] - c["date"]).dt.days
    c = c[c["hold_days"].between(1, 10)]
    c["on"] = c["n_open"] / c["close"] - 1
    c = c[c["on"].abs() < 0.35]
    c["buy_dow"] = c["date"].dt.dayofweek.map(DOW)
    c["limit_up_close"] = limit_up(c["p_close"].values, c["close"].values,
                                   c["date"].values, "KOSPI")
    c = c[~c["limit_up_close"]].copy()
    # 종목별 미거래일이 '긴 휴장'으로 둔갑하는 것을 차단
    c["mkt_days"] = c["date"].map(_mkt)
    return c[c["hold_days"] == c["mkt_days"]].copy()


def weekly(c, dow="금", topn=10, slip=0.0005):
    x = c[c["buy_dow"] == dow].sort_values(["date", "rk"]).groupby("date").head(topn)
    tax = x["date"].dt.year.map(TAX).fillna(0.0020).values
    buy = x["close"].values * (1 + slip) * (1 + FEE_BUY)
    sell = x["n_open"].values * (1 - slip) * (1 - FEE_SELL - tax)
    return x.assign(net=sell / buy - 1).groupby("date")["net"].mean()


def cash_sim(c, dow="금", slots=3, slip=0.0005, init=100_000):
    x = c[c["buy_dow"] == dow].sort_values(["date", "rk"])
    cash, eq = float(init), []
    for dt, g in x.groupby("date"):
        per, used, pnl = cash / slots, 0, 0.0
        for _, r in g.iterrows():
            if used >= slots:
                break
            bp = r["close"] * (1 + slip) * (1 + FEE_BUY)
            qty = int(per // bp)
            if qty < 1:
                continue
            sp = r["n_open"] * (1 - slip) * (1 - FEE_SELL - TAX.get(dt.year, 0.0020))
            pnl += qty * (sp - bp)
            used += 1
        cash += pnl
        eq.append((dt, cash))
    return pd.Series(dict(eq)).sort_index()


def main():
    c = panel(load_clean())
    ks = index_series("KOSPI", start="20141201")
    kyr = ks.groupby(ks.index.year).agg(["first", "last"])
    kyr["KOSPI"] = kyr["last"] / kyr["first"] - 1
    pd.set_option("display.width", 230, "display.unicode.east_asian_width", True)
    fm = lambda v: f"{v:+.4f}"

    print("=" * 78)
    print("■ 1. 요일 위약검정 (2015~2026, 상위10, 잔여마찰 0.05%)")
    print("=" * 78)
    rows = []
    for k in ("월", "화", "수", "목", "금"):
        s = weekly(c, dow=k)
        rows.append(dict(매수요일=k, 매매=len(s), 평균=s.mean(), 중앙=s.median(),
                         t값=tstat(s), 연환산=(1 + s).prod() ** (52 / len(s)) - 1))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=fm))
    t.to_csv(os.path.join(RESULTS, "friday_final_placebo.csv"),
             index=False, encoding="utf-8-sig")

    print()
    print("=" * 78)
    print("■ 2. 표본외 검정 — 전반기 / 후반기 분할")
    print("=" * 78)
    s = weekly(c)
    rows = []
    for lab, m in (("전반 2015~2020", s.index.year <= 2020),
                   ("후반 2021~2026", s.index.year >= 2021)):
        gg = s[m]
        rows.append(dict(구간=lab, 매매=len(gg), 평균=gg.mean(), 중앙=gg.median(),
                         t값=tstat(gg), 승률=(gg > 0).mean(),
                         연환산=(1 + gg).prod() ** (52 / len(gg)) - 1))
    print(pd.DataFrame(rows).to_string(index=False, float_format=fm))

    print()
    print("=" * 78)
    print("■ 3. 잔여마찰 민감도 (주 1회 매매 → 연간 비용 부담이 낮다)")
    print("=" * 78)
    rows = []
    for slip in (0.0, 0.0005, 0.001, 0.002, 0.003, 0.005):
        g = weekly(c, slip=slip)
        rows.append(dict(잔여마찰=f"{slip*100:.2f}%", 평균=g.mean(), t값=tstat(g),
                         승률=(g > 0).mean(),
                         연환산=(1 + g).prod() ** (52 / len(g)) - 1))
    print(pd.DataFrame(rows).to_string(index=False, float_format=fm))

    print()
    print("=" * 78)
    print("■ 4. 연도별 (잔여마찰 0.05%, 상위10)")
    print("=" * 78)
    rows = []
    for y, g in s.groupby(s.index.year):
        rows.append(dict(연도=y, KOSPI=kyr["KOSPI"].get(y, np.nan), 매매=len(g),
                         평균=g.mean(), 승률=(g > 0).mean(),
                         연수익=(1 + g).prod() - 1, 최저=g.min(), 최고=g.max()))
    t = pd.DataFrame(rows).set_index("연도")
    print(t.to_string(float_format=fm))
    print(f"  양수 {(t['연수익']>0).sum()}/{len(t)}개년 | 평균 {t['연수익'].mean():+.1%} | "
          f"중앙 {t['연수익'].median():+.1%}")
    t.to_csv(os.path.join(RESULTS, "friday_final_yearly.csv"), encoding="utf-8-sig")

    print()
    print("=" * 78)
    print("■ 5. 10만원 현실 시뮬레이션 (정수 주, 잔여마찰 0.05%)")
    print("=" * 78)
    rows = []
    for slots in (1, 3, 5, 10):
        e = cash_sim(c, slots=slots)
        yr = e.groupby(e.index.year).last()
        prev = pd.Series([100_000] + list(yr.values[:-1]), index=yr.index)
        rows.append(dict(분산=f"{slots}종목", 최종자산=round(e.iloc[-1]),
                         총배수=e.iloc[-1] / 100_000,
                         연환산=(e.iloc[-1] / 100_000) ** (1 / 11.72) - 1,
                         MDD=(e / e.cummax() - 1).min(),
                         흑자연도=f"{int((yr.values > prev.values).sum())}/{len(yr)}"))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    e = cash_sim(c, slots=3)
    e.to_csv(os.path.join(RESULTS, "friday_final_equity.csv"), encoding="utf-8-sig")
    yr = e.groupby(e.index.year).last()
    print("\n  3종목 분산 연말 자산:",
          {int(k): f"{v:,.0f}" for k, v in yr.items()})
    print(f"  같은 기간 KOSPI 보유: 10만원 → "
          f"{100_000 * ks.iloc[-1] / ks[ks.index >= '2015-01-02'].iloc[0]:,.0f}원")
    return c


if __name__ == "__main__":
    main()
