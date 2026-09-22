# -*- coding: utf-8 -*-
"""체결 마찰 실측 모델 — 슬리피지 가정을 데이터로 대체한다.

1차·2차 보고서는 모든 매매에 '편도 0.1%'라는 단일 슬리피지를 일괄 적용했다.
이것이 남은 유일한 근거 없는 가정이었다. 여기서 세 가지로 분해한다.

  (1) 호가 스프레드 — KRX 호가가격단위로 물리적 하한이 정해진다.
      단, **동시호가(시가·종가 단일가매매)에는 스프레드가 없다.**
      전원이 같은 가격에 체결되므로, 종가베팅에 스프레드를 물리는 것은 잘못이다.
  (2) 시장충격 — 주문금액 / 거래대금. 10만원 계좌에서는 사실상 0이다.
  (3) 미체결 위험 — 상한가 마감 종목은 종가 동시호가에 매수할 수 없다.
      급등주 종가베팅은 바로 이 종목들을 고르므로 영향이 크다.

즉 종가베팅의 진짜 마찰은 '가격이 밀리는 것'이 아니라 '못 사는 것'이다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import INTERIM, RESULTS

# ── 호가가격단위 ────────────────────────────────────────────────────────
# 2023-01-25 EXTURE 3.0 개편으로 코스피·코스닥 통일.
NEW_BINS = [2_000, 5_000, 20_000, 50_000, 200_000, 500_000]
NEW_TICK = [1, 5, 10, 50, 100, 500, 1_000]
# 2010~2023-01-24 (구 체계)
OLD_BINS_KOSPI = [5_000, 10_000, 50_000, 100_000, 500_000]
OLD_TICK_KOSPI = [5, 10, 50, 100, 500, 1_000]
OLD_BINS_KQ = [5_000, 10_000, 50_000]
OLD_TICK_KQ = [5, 10, 50, 100]
REFORM = pd.Timestamp("2023-01-25")


def tick_size(price, date=None, market="KOSPI"):
    """주가·시점·시장에 따른 호가가격단위(원)."""
    p = np.asarray(price, dtype=float)
    new = np.asarray(NEW_TICK)[np.searchsorted(NEW_BINS, p, side="right")]
    if date is None:
        return new
    d = pd.to_datetime(pd.Series(date)).values
    is_new = d >= np.datetime64(REFORM)
    if market == "KOSDAQ":
        old = np.asarray(OLD_TICK_KQ)[np.searchsorted(OLD_BINS_KQ, p, side="right")]
    else:
        old = np.asarray(OLD_TICK_KOSPI)[np.searchsorted(OLD_BINS_KOSPI, p, side="right")]
    return np.where(is_new, new, old)


def round_tick(price, date=None, market="KOSPI"):
    t = tick_size(price, date, market)
    return np.floor(np.asarray(price, dtype=float) / t) * t


def limit_up(p_close, close, date=None, market="KOSPI", band=0.30):
    """상한가 마감 여부. 가격제한폭은 2015-06-15부터 ±30%(이전 ±15%)."""
    d = pd.to_datetime(pd.Series(date)) if date is not None else None
    b = np.full(len(np.atleast_1d(p_close)), band, dtype=float)
    if d is not None:
        b = np.where(d.values < np.datetime64("2015-06-15"), 0.15, band)
    lim = round_tick(np.asarray(p_close, dtype=float) * (1 + b), date, market)
    return np.asarray(close, dtype=float) >= lim * 0.999


def limit_down(p_close, close, date=None, market="KOSPI", band=0.30):
    d = pd.to_datetime(pd.Series(date)) if date is not None else None
    b = np.full(len(np.atleast_1d(p_close)), band, dtype=float)
    if d is not None:
        b = np.where(d.values < np.datetime64("2015-06-15"), 0.15, band)
    lim = round_tick(np.asarray(p_close, dtype=float) * (1 - b), date, market)
    return np.asarray(close, dtype=float) <= lim * 1.001


# ── 분석 ────────────────────────────────────────────────────────────────

def spread_floor(c):
    """실제 매매 후보 가격분포에서 스프레드 하한(호가단위/주가)을 측정."""
    x = c.copy()
    x["mkt"] = np.where(x["market"] == "KOSDAQ", "KOSDAQ", "KOSPI")
    out = []
    for mk, g in x.groupby("mkt"):
        t = tick_size(g["close"].values, g["date"].values, mk)
        r = t / g["close"].values
        out.append(pd.Series(r, name=mk))
    r = pd.concat(out)
    return r


def main():
    c = pd.read_parquet(os.path.join(INTERIM, "candidates.parquet"))
    c = c[c["date"].between("2024-01-02", "2026-09-21")]
    pd.set_option("display.width", 220, "display.unicode.east_asian_width", True)

    print("=" * 78)
    print("■ A1. 호가 스프레드의 물리적 하한 (장중 시장가 매매에만 적용)")
    print("=" * 78)
    for rc, lab in (("rank_rvol", "RVOL급증 상위20"), ("rank_val", "거래대금 상위20")):
        t = c[c[rc] <= 20]
        r = spread_floor(t)
        q = r.quantile([.05, .25, .5, .75, .95])
        print(f"\n  {lab}  (n={len(r):,})")
        print(f"    1틱/주가:  5%={q[.05]:.4%}  25%={q[.25]:.4%}  중앙={q[.5]:.4%}  "
              f"75%={q[.75]:.4%}  95%={q[.95]:.4%}")
        print(f"    평균 {r.mean():.4%} | 현재 가정(편도 0.10%)은 중앙값의 "
              f"{0.001/r.median():.2f}배")

    print()
    print("=" * 78)
    print("■ A2. 시장충격 — 10만원 주문은 거래대금의 몇 %인가")
    print("=" * 78)
    for rc, lab in (("rank_rvol", "RVOL급증 상위20"), ("rank_val", "거래대금 상위20")):
        t = c[c[rc] <= 20].copy()
        t["val"] = t["close"] * t["volume"]
        ratio = 100_000 / t["val"]
        q = ratio.quantile([.5, .95, .99, 1.0])
        print(f"  {lab}: 중앙 {q[.5]:.6%} | 95% {q[.95]:.6%} | 최악 {q[1.0]:.4%}")
    print("  → 10만원 주문의 시장충격은 측정 가능한 수준 이하다(거래대금의 0.01% 미만).")

    print()
    print("=" * 78)
    print("■ A3. 미체결 위험 — 상한가 마감 종목은 종가에 살 수 없다")
    print("=" * 78)
    for rc, lab in (("rank_rvol", "RVOL급증 상위20"), ("rank_val", "거래대금 상위20")):
        t = c[c[rc] <= 20].copy()
        mk = np.where(t["market"] == "KOSDAQ", "KOSDAQ", "KOSPI")
        lu = np.zeros(len(t), dtype=bool)
        ld_open = np.zeros(len(t), dtype=bool)
        for m in ("KOSPI", "KOSDAQ"):
            s = mk == m
            if s.sum() == 0:
                continue
            lu[s] = limit_up(t.loc[s, "p_close"].values, t.loc[s, "close"].values,
                             t.loc[s, "date"].values, m)
        t["limit_up_close"] = lu
        # 전일 급등주(+15%↑) 부분집합 = D3 전략의 후보
        sub = t[t["p_ret"] >= 0.15]
        print(f"  {lab}")
        print(f"    전체 후보 중 상한가 마감: {t['limit_up_close'].mean():.2%} "
              f"({t['limit_up_close'].sum():,}/{len(t):,}건)")
        if len(sub):
            print(f"    급등주 후보 중 상한가 마감: {sub['limit_up_close'].mean():.2%} "
                  f"({sub['limit_up_close'].sum():,}/{len(sub):,}건)")
    return c


if __name__ == "__main__":
    main()
