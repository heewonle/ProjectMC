# -*- coding: utf-8 -*-
"""금요일 효과 — 타 시장 재현 검정 (한국 vs 미국, 2015~2026).

한국에서 찾은 규칙이 미국에서도 나타나는가.
  · 재현된다 → 보편 현상. 한국 데이터를 뒤져 찾은 우연이 아니라는 강력한 증거.
  · 재현되지 않는다 → 한국 시장 구조(개인 비중, 주말 관심, 가격제한폭 등)에
    특유한 현상으로 좁혀진다. 그 자체로도 의미 있는 결론이다.

비교는 **요일 패턴**으로 한다. 절대 수익률은 세금·수수료 체계가 달라 직접 비교가
안 되지만, "금요일 오버나이트가 다른 요일보다 큰가"는 시장 간 비교가 가능하다.

미국 시장 적용 시 차이
  · 가격제한폭이 없다 → 상한가 미체결 제약 없음
  · 증권거래세 없음 (SEC 수수료 0.00278% 수준) → 비용이 훨씬 낮다
  · 시가·종가 모두 경매(opening/closing cross)라 MOC/MOO 구조는 동일하다
  · 유동성 문턱은 달러 기준으로 환산 (10억원 ≈ $750K)
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, RAW_D
from engine import TAX, FEE_BUY, FEE_SELL
from frictions import limit_up
from run_friday_final import market_calendar
from run_regime import load_clean
from run_friday import tstat

DOW = {0: "월", 1: "화", 2: "수", 3: "목", 4: "금"}
DOW_EN = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri"}


def make_panel(d, min_price, min_val, min_valma, topn=20, kr=True):
    _mkt = market_calendar(d)
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(20, min_periods=20).mean().shift(1))
    d["rvol"] = d["val"] / d["val_ma"]
    d["days_span"] = g["date"].transform(lambda s: (s - s.shift(20)).dt.days)
    d["p_close"] = g["close"].shift(1)
    d["n_open"] = g["open"].shift(-1)
    d["n_date"] = g["date"].shift(-1)
    ok = (d["close"] >= min_price) & (d["val"] >= min_val) & \
         (d["val_ma"] >= min_valma) & d["rvol"].notna() & \
         (d["days_span"] <= 34) & d["n_open"].notna()
    c = d[ok].copy()
    c["rk"] = c.groupby("date")["rvol"].rank(ascending=False, method="first")
    c = c[c["rk"] <= topn].copy()
    c["hold_days"] = (c["n_date"] - c["date"]).dt.days
    c["mkt_days"] = c["date"].map(_mkt)          # §3 함정 6
    c = c[c["hold_days"] == c["mkt_days"]]
    c = c[c["hold_days"].between(1, 10)]
    c["on"] = c["n_open"] / c["close"] - 1
    c = c[c["on"].abs() < 0.35]
    c["dow"] = c["date"].dt.dayofweek.map(DOW if kr else DOW_EN)
    if kr:
        c["limit_up_close"] = limit_up(c["p_close"].values, c["close"].values,
                                       c["date"].values, "KOSPI")
        c = c[~c["limit_up_close"]]
    return c.copy()


def by_dow(c, order):
    rows = []
    for k in order:
        x = c[c["dow"] == k]
        dm = x.groupby("date")["on"].mean()
        rows.append(dict(요일=k, 건수=len(x), 평균=x["on"].mean(),
                         중앙=x["on"].median(), t값=tstat(dm),
                         평균보유일=x["hold_days"].mean()))
    t = pd.DataFrame(rows).set_index("요일")
    t["vs타요일"] = t["평균"] - t["평균"].drop(t["평균"].index[-1]).mean()
    return t


def net_weekly(c, dow, topn=10, slip=0.0005, tax_fn=None):
    x = c[c["dow"] == dow].sort_values(["date", "rk"]).groupby("date").head(topn)
    tax = tax_fn(x["date"]) if tax_fn else 0.0
    buy = x["close"].values * (1 + slip) * (1 + FEE_BUY)
    sell = x["n_open"].values * (1 - slip) * (1 - FEE_SELL - tax)
    return x.assign(net=sell / buy - 1).groupby("date")["net"].mean()


def main():
    pd.set_option("display.width", 230, "display.unicode.east_asian_width", True)
    fm = lambda v: f"{v:+.4f}"

    # ── 한국 ──
    kr = make_panel(load_clean(), 1000, 1e9, 3e8, kr=True)
    kr = kr[kr["date"] >= "2015-01-01"]
    print("=" * 78)
    print("■ 한국 (KOSPI+KOSDAQ) — 매수요일별 오버나이트, RVOL 상위20")
    print("=" * 78)
    tk = by_dow(kr, ["월", "화", "수", "목", "금"])
    print(tk.to_string(float_format=fm))

    # ── 미국 ──
    us = pd.read_parquet(os.path.join(RAW_D, "us_daily.parquet"))
    us = us[us["date"] >= "2015-01-01"]
    print(f"\n미국 원본: {len(us):,}행 / {us['code'].nunique()}종목")
    uu = make_panel(us, 1.0, 750_000, 225_000, kr=False)
    print("=" * 78)
    print("■ 미국 (NASDAQ+NYSE+AMEX) — 매수요일별 오버나이트, RVOL 상위20")
    print("=" * 78)
    tu = by_dow(uu, ["Mon", "Tue", "Wed", "Thu", "Fri"])
    print(tu.to_string(float_format=fm))

    # ── 비교 ──
    print()
    print("=" * 78)
    print("■ 두 시장 비교 — 금요일 프리미엄 (금요일 평균 − 나머지 4일 평균)")
    print("=" * 78)
    rows = []
    for lab, t, fri in (("한국", tk, "금"), ("미국", tu, "Fri")):
        oth = t.drop(index=fri)["평균"].mean()
        rows.append(dict(시장=lab, 금요일=t.loc[fri, "평균"], 나머지평균=oth,
                         차이=t.loc[fri, "평균"] - oth,
                         배수=t.loc[fri, "평균"] / oth if oth else np.nan,
                         금요일t=t.loc[fri, "t값"], 건수=int(t.loc[fri, "건수"])))
    cmp = pd.DataFrame(rows)
    print(cmp.to_string(index=False, float_format=fm))
    cmp.to_csv(os.path.join(RESULTS, "crossmarket_compare.csv"),
               index=False, encoding="utf-8-sig")
    tk.to_csv(os.path.join(RESULTS, "crossmarket_kr.csv"), encoding="utf-8-sig")
    tu.to_csv(os.path.join(RESULTS, "crossmarket_us.csv"), encoding="utf-8-sig")

    # ── 미국 전략 성과 (세금 없음) ──
    print()
    print("=" * 78)
    print("■ 미국에서 같은 전략을 돌리면 (SEC 수수료 0.00278%, 거래세 없음)")
    print("=" * 78)
    rows = []
    for k in ["Mon", "Tue", "Wed", "Thu", "Fri"]:
        s = net_weekly(uu, k, topn=10, slip=0.0005,
                       tax_fn=lambda d: np.full(len(d), 0.0000278))
        rows.append(dict(매수요일=k, 매매=len(s), 평균=s.mean(), 중앙=s.median(),
                         t값=tstat(s), 승률=(s > 0).mean(),
                         연환산=(1 + s).prod() ** (52 / len(s)) - 1))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=fm))
    t.to_csv(os.path.join(RESULTS, "crossmarket_us_strategy.csv"),
             index=False, encoding="utf-8-sig")

    # ── 미국 연도별 ──
    s = net_weekly(uu, "Fri", topn=10, slip=0.0005,
                   tax_fn=lambda d: np.full(len(d), 0.0000278))
    print()
    print("■ 미국 금요일 전략 연도별")
    rows = []
    for y, g in s.groupby(s.index.year):
        rows.append(dict(연도=y, 매매=len(g), 평균=g.mean(), 승률=(g > 0).mean(),
                         연수익=(1 + g).prod() - 1))
    ty = pd.DataFrame(rows).set_index("연도")
    print(ty.to_string(float_format=fm))
    print(f"  양수 {(ty['연수익']>0).sum()}/{len(ty)}개년")
    ty.to_csv(os.path.join(RESULTS, "crossmarket_us_yearly.csv"), encoding="utf-8-sig")
    return kr, uu


if __name__ == "__main__":
    main()
