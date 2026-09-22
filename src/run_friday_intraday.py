# -*- coding: utf-8 -*-
"""금요일 효과 — 결정적 검정: 15:20에 실제로 알 수 있는 정보만으로 선정.

run_friday_robust.py의 R1은 두 가지를 섞어버렸다.
  (a) 진짜 룩어헤드 제거 — 종가 동시호가까지 포함한 거래대금을 쓰면 안 된다
  (b) 전략 자체의 변경 — '오늘 뜨거운 종목'을 '어제 뜨거웠던 종목'으로 바꿔버림
(b)는 다른 전략이므로 (a)만 떼어내야 한다.

여기서는 **60분봉으로 장중 누적 거래대금(09:00~15:00)만** 써서 순위를 매긴다.
실제 매매에서 15:20 동시호가 진입 직전에 관측 가능한 정보의 보수적 근사다.
비교 대상은 같은 기간·같은 유니버스의 '당일 전체 거래대금' 선정이다.

제약: 60분봉이 있는 2024-01 ~ 2026-09 (약 130 금요일)로 한정된다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW_H, INTERIM, RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
from frictions import limit_up
from run_friday_final import market_calendar
from run_friday import tstat

START, END = "2024-01-02", "2026-09-21"
DOW = {0: "월", 1: "화", 2: "수", 3: "목", 4: "금"}


def intraday_value():
    """60분봉에서 (종목,날짜)별 장중 누적 거래대금 — 종가 동시호가 제외."""
    h = pd.read_parquet(os.path.join(RAW_H, "hourly.parquet"))
    h["dt"] = pd.to_datetime(h["dt"], utc=True).dt.tz_convert("Asia/Seoul")
    h["date"] = h["dt"].dt.normalize().dt.tz_localize(None)
    h = h[(h["dt"].dt.hour >= 9) & (h["dt"].dt.hour <= 15)]
    h["tp"] = (h["high"] + h["low"] + h["close"]) / 3
    h["pv"] = h["tp"] * h["volume"]
    g = h.groupby(["code", "date"], as_index=False).agg(
        intra_val=("pv", "sum"), intra_vol=("volume", "sum"), nbar=("close", "size"))
    return g[g["nbar"] >= 5]                      # 하루 6봉 중 5봉 이상 있는 날만


def build():
    d = pd.read_parquet(os.path.join(INTERIM, "daily_clean.parquet"))
    _mkt = market_calendar(d)
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(20, min_periods=20).mean().shift(1))
    d["days_span"] = g["date"].transform(lambda s: (s - s.shift(20)).dt.days)
    d["p_close"] = g["close"].shift(1)
    d["n_open"] = g["open"].shift(-1)
    d["n_date"] = g["date"].shift(-1)
    iv = intraday_value()
    d = d.merge(iv, on=["code", "date"], how="left")

    # 두 가지 RVOL: 당일 전체(룩어헤드 有) vs 장중 15:00까지(룩어헤드 無)
    d["rvol_full"] = d["val"] / d["val_ma"]
    d["rvol_intra"] = d["intra_val"] / d["val_ma"]

    ok = (d["close"] >= 1000) & (d["val_ma"] >= 3e8) & (d["days_span"] <= 34) & \
         d["n_open"].notna() & d["intra_val"].notna() & \
         d["date"].between(START, END)
    c = d[ok].copy()
    c["hold_days"] = (c["n_date"] - c["date"]).dt.days
    c["mkt_days"] = c["date"].map(_mkt)          # §3 함정 6
    c = c[c["hold_days"] == c["mkt_days"]]
    c = c[c["hold_days"].between(1, 10)]
    c["on"] = c["n_open"] / c["close"] - 1
    c = c[c["on"].abs() < 0.35]
    c["buy_dow"] = c["date"].dt.dayofweek.map(DOW)
    c["limit_up_close"] = limit_up(c["p_close"].values, c["close"].values,
                                   c["date"].values, "KOSPI")
    return c[~c["limit_up_close"]].copy()


def weekly(c, rank_col, val_col, dow="금", topn=10, slip=0.0005):
    x = c[(c["buy_dow"] == dow) & (c[val_col] >= 1e9)].copy()
    x["rk"] = x.groupby("date")[rank_col].rank(ascending=False, method="first")
    x = x[x["rk"] <= 20].sort_values(["date", "rk"]).groupby("date").head(topn)
    tax = x["date"].dt.year.map(TAX).fillna(0.0018).values
    buy = x["close"].values * (1 + slip) * (1 + FEE_BUY)
    sell = x["n_open"].values * (1 - slip) * (1 - FEE_SELL - tax)
    return x.assign(net=sell / buy - 1).groupby("date")["net"].mean()


def main():
    c = build()
    pd.set_option("display.width", 230, "display.unicode.east_asian_width", True)
    fm = lambda v: f"{v:+.4f}"
    print(f"표본: {c['date'].nunique()}거래일, {len(c):,}건 "
          f"({c['date'].min().date()} ~ {c['date'].max().date()})")

    # 순위 일치도
    x = c[c["val"] >= 1e9].copy()
    x["rk_full"] = x.groupby("date")["rvol_full"].rank(ascending=False, method="first")
    x["rk_intra"] = x.groupby("date")["rvol_intra"].rank(ascending=False, method="first")
    top_f = x[x["rk_full"] <= 10]
    ov = top_f.groupby("date").apply(
        lambda g: (g["rk_intra"] <= 10).mean(), include_groups=False)
    print(f"상위10 종목 일치율 (당일전체 기준 상위10 중 장중기준으로도 상위10): "
          f"{ov.mean():.1%}")
    # 순위 상관 (피어슨 on ranks = 스피어만)
    rc = x.groupby("date").apply(
        lambda g: g["rk_full"].corr(g["rk_intra"]), include_groups=False)
    print(f"일별 순위 상관 평균: {rc.mean():.3f}")

    print()
    print("=" * 78)
    print("■ 결정적 검정 — 금요일 종가 매수 → 월요일 시가 매도 (잔여마찰 0.05%)")
    print("=" * 78)
    rows = []
    for lab, rc, vc in (("① 당일 전체 거래대금 선정 (룩어헤드 有)", "rvol_full", "val"),
                        ("② 장중 15:00까지만 (룩어헤드 無)", "rvol_intra", "intra_val")):
        s = weekly(c, rc, vc)
        rows.append(dict(선정정보=lab, 매매=len(s), 평균=s.mean(), 중앙=s.median(),
                         t값=tstat(s), 누적=(1 + s).prod() - 1,
                         연환산=(1 + s).prod() ** (52 / len(s)) - 1))
    print(pd.DataFrame(rows).to_string(index=False, float_format=fm))

    print()
    print("=" * 78)
    print("■ 요일 위약검정 — 장중 정보만 사용 (룩어헤드 無)")
    print("=" * 78)
    rows = []
    for k in ("월", "화", "수", "목", "금"):
        s = weekly(c, "rvol_intra", "intra_val", dow=k)
        rows.append(dict(매수요일=k, 매매=len(s), 평균=s.mean(), 중앙=s.median(),
                         t값=tstat(s), 연환산=(1 + s).prod() ** (52 / len(s)) - 1))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=fm))
    t.to_csv(os.path.join(RESULTS, "friday_intraday_placebo.csv"),
             index=False, encoding="utf-8-sig")
    return c


if __name__ == "__main__":
    main()
