# -*- coding: utf-8 -*-
"""금요일 효과 — 반증 시도 (robustness).

앞선 결과(주 +0.49%, t=7.8, 12/12개년)가 진짜인지 깎아본다.
이 연구가 반복해서 배운 것: 그럴듯한 엣지는 대개 가정에서 나온다.

R1 룩어헤드 제거 : 종목 선정에 당일 거래대금(종가 동시호가 포함)을 쓰면 15:20 시점에
                   알 수 없는 정보다. **전일(목요일) 종가까지의 정보만으로** 선정해 재검정.
R2 매도 체결     : 월요일 시가가 하한가면 팔 수 없다. 해당 건 제외 시 영향.
R3 표본외        : 전반기(2015~2020)에서 규칙을 확정하고 후반기(2021~2026)에서 검증.
R4 10만원 현실   : 정수 주 단위, 현금 잔여 반영한 실제 금액.
R5 요일 위약검정 : 다른 요일에 같은 규칙을 적용하면 얼마나 나오는가(다중검정 감각).
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
from frictions import limit_up, limit_down
from run_regime import load_clean, RVOL_WIN, MIN_PRICE, MIN_VAL, MIN_VALMA
from run_friday import tstat

DOW = {0: "월", 1: "화", 2: "수", 3: "목", 4: "금"}


def panel(d, topn=20, lag_select=False):
    """lag_select=True 면 D-1 종가까지의 정보만으로 D일 후보를 정한다(룩어헤드 완전 제거)."""
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean().shift(1))
    d["rvol"] = d["val"] / d["val_ma"]
    d["days_span"] = g["date"].transform(lambda s: (s - s.shift(RVOL_WIN)).dt.days)
    d["p_close"] = g["close"].shift(1)
    d["n_open"] = g["open"].shift(-1)
    d["n_low"] = g["low"].shift(-1)
    d["n_date"] = g["date"].shift(-1)
    # 선정에 쓸 지표
    d["sel_rvol"] = g["rvol"].shift(1) if lag_select else d["rvol"]
    d["sel_val"] = g["val"].shift(1) if lag_select else d["val"]
    d["sel_valma"] = g["val_ma"].shift(1) if lag_select else d["val_ma"]
    d["sel_close"] = g["close"].shift(1) if lag_select else d["close"]

    ok = (d["sel_close"] >= MIN_PRICE) & (d["sel_val"] >= MIN_VAL) & \
         (d["sel_valma"] >= MIN_VALMA) & d["sel_rvol"].notna() & \
         (d["days_span"] <= 34) & d["n_open"].notna()
    c = d[ok].copy()
    c["rk"] = c.groupby("date")["sel_rvol"].rank(ascending=False, method="first")
    c = c[c["rk"] <= topn].copy()
    c["hold_days"] = (c["n_date"] - c["date"]).dt.days
    c = c[c["hold_days"].between(1, 10)]
    c["on"] = c["n_open"] / c["close"] - 1
    c = c[c["on"].abs() < 0.35]
    c["buy_dow"] = c["date"].dt.dayofweek.map(DOW)
    c["limit_up_close"] = limit_up(c["p_close"].values, c["close"].values,
                                   c["date"].values, "KOSPI")
    c["limit_down_next_open"] = limit_down(c["close"].values, c["n_open"].values,
                                           c["n_date"].values, "KOSPI")
    return c


def weekly(cf, dow="금", topn=10, slip=0.0005, drop_ld=False):
    x = cf[cf["buy_dow"] == dow]
    if drop_ld:
        x = x[~x["limit_down_next_open"]]
    x = x.sort_values(["date", "rk"]).groupby("date").head(topn)
    tax = x["date"].dt.year.map(TAX).fillna(0.0020).values
    buy = x["close"].values * (1 + slip) * (1 + FEE_BUY)
    sell = x["n_open"].values * (1 - slip) * (1 - FEE_SELL - tax)
    return x.assign(net=sell / buy - 1).groupby("date")["net"].mean()


def cash_sim(cf, dow="금", slots=3, slip=0.0005, init=100_000):
    """10만원, 정수 주 단위, 현금 잔여 그대로."""
    x = cf[(cf["buy_dow"] == dow) & (~cf["limit_up_close"])]
    x = x.sort_values(["date", "rk"])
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
            tax = TAX.get(dt.year, 0.0020)
            sp = r["n_open"] * (1 - slip) * (1 - FEE_SELL - tax)
            pnl += qty * (sp - bp)
            used += 1
        cash += pnl
        eq.append((dt, cash))
    return pd.Series(dict(eq)).sort_index()


def main():
    d = load_clean()
    pd.set_option("display.width", 230, "display.unicode.east_asian_width", True)
    fm = lambda v: f"{v:+.4f}"

    base = panel(d.copy(), lag_select=False)
    lag = panel(d.copy(), lag_select=True)
    bf = base[~base["limit_up_close"]]
    lf = lag[~lag["limit_up_close"]]

    print("=" * 78)
    print("■ R1. 룩어헤드 제거 — 선정을 D-1 정보로만")
    print("=" * 78)
    rows = []
    for lab, x in (("당일 거래대금으로 선정(기존)", bf), ("전일까지 정보로만 선정", lf)):
        s = weekly(x)
        rows.append(dict(선정방식=lab, 매매=len(s), 평균=s.mean(), 중앙=s.median(),
                         t값=tstat(s), 연환산=(1 + s).prod() ** (52 / len(s)) - 1))
    print(pd.DataFrame(rows).to_string(index=False, float_format=fm))

    print()
    print("=" * 78)
    print("■ R2. 월요일 시가 하한가 → 매도 불가분 제외")
    print("=" * 78)
    rows = []
    for lab, ld in (("전체", False), ("하한가 시가 제외", True)):
        s = weekly(lf, drop_ld=ld)
        rows.append(dict(구분=lab, 매매=len(s), 평균=s.mean(), t값=tstat(s),
                         연환산=(1 + s).prod() ** (52 / len(s)) - 1))
    print(pd.DataFrame(rows).to_string(index=False, float_format=fm))
    print(f"  월요일 시가 하한가 비율: {lf['limit_down_next_open'].mean():.3%}")

    print()
    print("=" * 78)
    print("■ R3. 표본외 검정 — 전반기에서 보고 후반기에서 확인")
    print("=" * 78)
    s = weekly(lf)
    rows = []
    for lab, m in (("전반 2015~2020", s.index.year <= 2020),
                   ("후반 2021~2026", s.index.year >= 2021)):
        g = s[m]
        rows.append(dict(구간=lab, 매매=len(g), 평균=g.mean(), 중앙=g.median(),
                         t값=tstat(g), 연환산=(1 + g).prod() ** (52 / len(g)) - 1))
    print(pd.DataFrame(rows).to_string(index=False, float_format=fm))

    print()
    print("=" * 78)
    print("■ R5. 요일 위약검정 — 같은 규칙을 다른 요일에 (룩어헤드 제거본)")
    print("=" * 78)
    rows = []
    for k in ("월", "화", "수", "목", "금"):
        s = weekly(lf, dow=k)
        rows.append(dict(매수요일=k, 매매=len(s), 평균=s.mean(), 중앙=s.median(),
                         t값=tstat(s), 연환산=(1 + s).prod() ** (52 / len(s)) - 1))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=fm))
    t.to_csv(os.path.join(RESULTS, "friday_placebo.csv"), index=False, encoding="utf-8-sig")

    print()
    print("=" * 78)
    print("■ R4. 10만원 현실 시뮬레이션 (룩어헤드 제거, 정수 주, 잔여마찰 0.05%)")
    print("=" * 78)
    rows = []
    for slots in (1, 3, 5):
        e = cash_sim(lf, slots=slots)
        yr = e.groupby(e.index.year).last()
        prev = pd.Series([100_000] + list(yr.values[:-1]), index=yr.index)
        rows.append(dict(분산=f"{slots}종목", 최종자산=round(e.iloc[-1]),
                         총배수=e.iloc[-1] / 100_000,
                         연환산=(e.iloc[-1] / 100_000) ** (1 / 11.7) - 1,
                         MDD=(e / e.cummax() - 1).min(),
                         흑자연도=f"{int((yr.values > prev.values).sum())}/{len(yr)}"))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    e = cash_sim(lf, slots=3)
    yr = e.groupby(e.index.year).last()
    print("\n  3종목 분산 연말 자산:")
    print("   ", {int(k): f"{v:,.0f}" for k, v in yr.items()})
    e.to_csv(os.path.join(RESULTS, "friday_cash_equity.csv"), encoding="utf-8-sig")
    return lf


if __name__ == "__main__":
    main()
