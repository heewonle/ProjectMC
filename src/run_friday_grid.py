# -*- coding: utf-8 -*-
"""금요일 효과 — 파라미터 격자 + 체결 시점 불확실성.

(1) 격자 탐색: 봉우리가 평평한가 뾰족한가. 뾰족하면 과적합 신호다.
    축: RVOL 윈도 / 유동성 문턱 / 종목수 / 청산 시점

(2) 체결 시점 불확실성: 전략은 15:20 동시호가에 종가로 산다. 종가는 주문 시점에
    모른다. 60분봉으로 15:00 시점 가격을 관측해
      · 15:00 → 종가 가격 변동의 크기를 측정하고
      · **15:00에 장중 시장가로 사는 대안**(스프레드 1틱을 내지만 가격을 안다)
        과 성과를 비교한다.
    둘 다 성립하면 실행 방식에 대한 의존도가 낮다는 뜻이다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, RAW_H, INTERIM
from engine import TAX, FEE_BUY, FEE_SELL
from frictions import limit_up, tick_size
from run_regime import load_clean
from run_friday import tstat

SLIP = 0.0005


def panel(d, rvol_win=20, min_val=1e9, min_valma=3e8, min_price=1000, topn=20):
    from run_friday_final import market_calendar
    _mkt = market_calendar(d)
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(rvol_win, min_periods=rvol_win).mean().shift(1))
    d["rvol"] = d["val"] / d["val_ma"]
    d["days_span"] = g["date"].transform(lambda s: (s - s.shift(rvol_win)).dt.days)
    d["p_close"] = g["close"].shift(1)
    d["n_open"] = g["open"].shift(-1)
    d["n_close"] = g["close"].shift(-1)
    d["n_date"] = g["date"].shift(-1)
    ok = (d["close"] >= min_price) & (d["val"] >= min_val) & \
         (d["val_ma"] >= min_valma) & d["rvol"].notna() & \
         (d["days_span"] <= rvol_win * 1.7) & d["n_open"].notna()
    c = d[ok].copy()
    c["rk"] = c.groupby("date")["rvol"].rank(ascending=False, method="first")
    c = c[c["rk"] <= topn].copy()
    c["hold_days"] = (c["n_date"] - c["date"]).dt.days
    c = c[c["hold_days"].between(1, 10)]
    c["on"] = c["n_open"] / c["close"] - 1
    c = c[c["on"].abs() < 0.35]
    c["buy_dow"] = c["date"].dt.dayofweek.map({0: "월", 1: "화", 2: "수", 3: "목", 4: "금"})
    c["limit_up_close"] = limit_up(c["p_close"].values, c["close"].values,
                                   c["date"].values, "KOSPI")
    c = c[~c["limit_up_close"]].copy()
    c["mkt_days"] = c["date"].map(_mkt)          # §3 함정 6
    return c[c["hold_days"] == c["mkt_days"]].copy()


def wk(c, exit_col="n_open", dow="금", topn=10, slip=SLIP):
    x = c[c["buy_dow"] == dow].sort_values(["date", "rk"]).groupby("date").head(topn)
    tax = x["date"].dt.year.map(TAX).fillna(0.0020).values
    buy = x["close"].values * (1 + slip) * (1 + FEE_BUY)
    sell = x[exit_col].values * (1 - slip) * (1 - FEE_SELL - tax)
    s = x.assign(net=sell / buy - 1).groupby("date")["net"].mean()
    return s


def summ(s):
    return dict(매매=len(s), 평균=s.mean(), t값=tstat(s), 승률=(s > 0).mean(),
                연환산=(1 + s).prod() ** (52 / len(s)) - 1)


def main():
    d0 = load_clean()
    pd.set_option("display.width", 230, "display.unicode.east_asian_width", True)
    fm = lambda v: f"{v:+.4f}"

    print("=" * 78)
    print("■ 격자 1. RVOL 윈도 × 종목수  (t값)")
    print("=" * 78)
    tab = {}
    for w in (10, 20, 40, 60):
        c = panel(d0.copy(), rvol_win=w)
        tab[f"{w}일"] = {f"상위{n}": tstat(wk(c, topn=n)) for n in (3, 5, 10, 15, 20)}
    m = pd.DataFrame(tab).T
    m.index.name = "RVOL윈도"
    print(m.to_string(float_format=lambda v: f"{v:+.2f}"))
    m.to_csv(os.path.join(RESULTS, "friday_grid_rvolwin.csv"), encoding="utf-8-sig")

    print()
    print("=" * 78)
    print("■ 격자 2. 유동성 문턱 × 종목수  (t값)")
    print("=" * 78)
    tab = {}
    for v, lab in ((3e8, "3억"), (1e9, "10억"), (5e9, "50억"), (2e10, "200억")):
        c = panel(d0.copy(), min_val=v)
        tab[lab] = {f"상위{n}": tstat(wk(c, topn=n)) for n in (3, 5, 10, 15, 20)}
    m = pd.DataFrame(tab).T
    m.index.name = "당일거래대금 하한"
    print(m.to_string(float_format=lambda v: f"{v:+.2f}"))
    m.to_csv(os.path.join(RESULTS, "friday_grid_liquidity.csv"), encoding="utf-8-sig")

    c = panel(d0.copy())
    print()
    print("=" * 78)
    print("■ 격자 3. 청산 시점 — 월요일 시가 vs 월요일 종가")
    print("=" * 78)
    rows = []
    for col, lab in (("n_open", "월요일 시가"), ("n_close", "월요일 종가")):
        for n in (3, 10, 20):
            rows.append({"청산": lab, "종목수": n, **summ(wk(c, exit_col=col, topn=n))})
    print(pd.DataFrame(rows).to_string(index=False, float_format=fm))

    # ── 체결 시점 불확실성 ────────────────────────────────────────────
    print()
    print("=" * 78)
    print("■ 체결 시점 불확실성 — 15:00에 보고 종가에 산다 (2024~2026)")
    print("=" * 78)
    h = pd.read_parquet(os.path.join(RAW_H, "hourly.parquet"))
    h["dt"] = pd.to_datetime(h["dt"], utc=True).dt.tz_convert("Asia/Seoul")
    h["date"] = h["dt"].dt.normalize().dt.tz_localize(None)
    last = h[h["dt"].dt.hour == 14].groupby(["code", "date"], as_index=False)["close"].last()
    last = last.rename(columns={"close": "px1500"})
    x = c[c["buy_dow"] == "금"].merge(last, on=["code", "date"], how="inner")
    # Yahoo/네이버 가격 기준 차이 보정: 같은 날 종가 대비 5% 넘게 어긋나면 제외
    x["dev"] = x["px1500"] / x["close"] - 1
    x = x[x["dev"].abs() < 0.15]
    print(f"  표본 {len(x):,}건 / {x['date'].nunique()}개 금요일")
    q = (-x["dev"]).quantile([.05, .25, .5, .75, .95])   # 15:00 → 종가 변동
    print(f"  15:00 → 종가 가격변동:  5%={q[.05]:+.3%}  25%={q[.25]:+.3%}  "
          f"중앙={q[.5]:+.3%}  75%={q[.75]:+.3%}  95%={q[.95]:+.3%}")
    print(f"  평균 {(-x['dev']).mean():+.4%} | 표준편차 {(-x['dev']).std():.4%}")
    print("  → 평균이 0 근처면 '종가를 모르고 주문하는' 것이 체계적 손해는 아니라는 뜻이다.")

    print()
    print("  대안 실행: 15:00에 장중 시장가로 매수 (가격을 알지만 스프레드 1틱을 낸다)")
    tk = tick_size(x["px1500"].values, x["date"].values, "KOSPI") / x["px1500"].values
    tax = x["date"].dt.year.map(TAX).fillna(0.0018).values
    rows = []
    for lab, entry, slip_in in (("종가 동시호가 매수(기존)", x["close"].values,
                                 np.full(len(x), SLIP)),
                                ("15:00 장중 시장가 매수", x["px1500"].values, tk)):
        buy = entry * (1 + slip_in) * (1 + FEE_BUY)
        sell = x["n_open"].values * (1 - SLIP) * (1 - FEE_SELL - tax)
        s = x.assign(net=sell / buy - 1).sort_values(["date", "rk"]).groupby("date").head(10)
        s = s.groupby("date")["net"].mean()
        rows.append({"실행방식": lab, **summ(s)})
    print(pd.DataFrame(rows).to_string(index=False, float_format=fm))
    return c


if __name__ == "__main__":
    main()
