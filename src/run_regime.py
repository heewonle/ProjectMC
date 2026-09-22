# -*- coding: utf-8 -*-
"""레짐 의존성 검정 (2015~2026) — 결론이 강세장 구간의 산물인가.

REPORT.md §6-5 한계를 직접 검정한다. 연도별로
  · 오버나이트 구간(전일종가→시가) 평균수익률
  · 장중 구간(시가→종가) 평균수익률
을 계산하고, KOSPI 연간 등락률(강세/약세)과 대조한다.

주의: 상장폐지 보정은 2024~2026년분만 되어 있다. 2015~2023년은 생존편향이
      더 크게 남으므로, 이 분석의 결론은 '부호와 유의성의 안정성'에 한정한다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW_D, INTERIM, RESULTS
from benchmarks import index_series

RVOL_WIN = 20
MIN_PRICE, MIN_VAL, MIN_VALMA = 1_000, 1e9, 3e8


def load_clean():
    d = pd.read_parquet(os.path.join(RAW_D, "daily_long.parquet"))
    halt = (d[["open", "high", "low"]] <= 0).any(axis=1) | (d["volume"] <= 0)
    bad = (d["high"] < d["low"]) | (d["high"] < d["open"]) | (d["high"] < d["close"]) | \
          (d["low"] > d["open"]) | (d["low"] > d["close"])
    d = d[~halt & ~bad].sort_values(["code", "date"]).reset_index(drop=True)
    print(f"정제 후 {len(d):,}행 / {d['code'].nunique()}종목 / "
          f"{d['date'].min().date()}~{d['date'].max().date()}")
    return d


def decompose(d, label):
    """전 종목 대조군: 연도별 오버나이트 vs 장중."""
    g = d.groupby("code", sort=False)
    d = d.assign(p_close=g["close"].shift(1), p_date=g["date"].shift(1))
    d = d[(d["date"] - d["p_date"]).dt.days <= 5]
    d = d.assign(on=d["open"] / d["p_close"] - 1, it=d["close"] / d["open"] - 1)
    d = d[d["on"].abs() < 0.35]
    out = []
    for y, x in d.groupby(d["date"].dt.year):
        a = x.groupby("date")["on"].mean()
        b = x.groupby("date")["it"].mean()
        out.append(dict(연도=y, 구분=label, 종목수=x["code"].nunique(), 관측=len(x),
                        오버나이트=a.mean(), t_on=a.mean() / a.std() * np.sqrt(len(a)),
                        장중=b.mean(), t_it=b.mean() / b.std() * np.sqrt(len(b))))
    return pd.DataFrame(out)


def rvol_universe(d, topn=20):
    """장기 데이터로 RVOL 급증 상위 유니버스 재구성 (D-1 정보만 사용)."""
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean().shift(1))
    d["rvol"] = d["val"] / d["val_ma"]
    d["days_span"] = g["date"].transform(lambda s: (s - s.shift(RVOL_WIN)).dt.days)
    cols = ["close", "val", "rvol", "val_ma", "days_span"]
    prev = d[["code", "date"] + cols].copy()
    prev.columns = ["code", "date"] + ["p_" + c for c in cols]
    pg = prev.groupby("code", sort=False)
    for c in prev.columns[2:]:
        prev[c] = pg[c].shift(1)
    d = d.merge(prev, on=["code", "date"], how="left")
    ok = (d["p_close"] >= MIN_PRICE) & (d["p_val"] >= MIN_VAL) & \
         (d["p_val_ma"] >= MIN_VALMA) & d["p_rvol"].notna() & (d["p_days_span"] <= 34)
    c = d[ok].copy()
    c["rk"] = c.groupby("date")["p_rvol"].rank(ascending=False, method="first")
    c = c[c["rk"] <= topn].copy()
    c["on"] = c["open"] / c["p_close"] - 1
    c["it"] = c["close"] / c["open"] - 1
    c = c[c["on"].abs() < 0.35]
    out = []
    for y, x in c.groupby(c["date"].dt.year):
        a = x.groupby("date")["on"].mean()
        b = x.groupby("date")["it"].mean()
        out.append(dict(연도=y, 구분="RVOL급증 상위20", 종목수=x["code"].nunique(), 관측=len(x),
                        오버나이트=a.mean(), t_on=a.mean() / a.std() * np.sqrt(len(a)),
                        장중=b.mean(), t_it=b.mean() / b.std() * np.sqrt(len(b))))
    return pd.DataFrame(out)


def main():
    d = load_clean()
    allx = decompose(d.copy(), "전 종목")
    uni = rvol_universe(d.copy())
    ks = index_series("KOSPI", start="20141201")
    kyr = ks.groupby(ks.index.year).agg(["first", "last"])
    kyr["KOSPI연간"] = kyr["last"] / kyr["first"] - 1

    res = pd.concat([allx, uni], ignore_index=True)
    res = res.merge(kyr[["KOSPI연간"]], left_on="연도", right_index=True, how="left")
    res["장세"] = np.where(res["KOSPI연간"] > 0.05, "강세",
                          np.where(res["KOSPI연간"] < -0.05, "약세", "보합"))
    res.to_csv(os.path.join(RESULTS, "regime.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220, "display.unicode.east_asian_width", True)
    for lab in ("전 종목", "RVOL급증 상위20"):
        x = res[res["구분"] == lab][["연도", "장세", "KOSPI연간", "관측",
                                     "오버나이트", "t_on", "장중", "t_it"]]
        print(f"\n■ {lab} — 연도별 수익 구조")
        print(x.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
        bull = x[x["장세"] == "강세"]; bear = x[x["장세"] == "약세"]
        print(f"  강세장 {len(bull)}개년 평균: 오버나이트 {bull['오버나이트'].mean():+.4f} / "
              f"장중 {bull['장중'].mean():+.4f}")
        if len(bear):
            print(f"  약세장 {len(bear)}개년 평균: 오버나이트 {bear['오버나이트'].mean():+.4f} / "
                  f"장중 {bear['장중'].mean():+.4f}")
        print(f"  장중이 음수인 해: {(x['장중'] < 0).sum()}/{len(x)}개년")
    return res


if __name__ == "__main__":
    main()
