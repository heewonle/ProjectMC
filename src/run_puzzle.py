# -*- coding: utf-8 -*-
"""남은 수수께끼 — 왜 '거래량 급증 종목'에서만 휴장시간 비례가 성립하는가.

§4.15에서 확인된 것
  · RVOL 상위20 : 오버나이트 = 0.214% x 휴장일수 (절편 0, 기울기 t=13.2) — 정확한 비례
  · 전 종목      : 주말(3일) 갭이 평일(1일) 갭의 0.50배 — 비례가 전혀 성립 안 함

같은 시장, 같은 기간인데 왜 다른가. 다섯 갈래로 검정한다.

  P1 연속성   : RVOL이 커질수록 '일수당 기울기'가 매끄럽게 커지는가, 아니면
                특정 지점에서 튀는가. 강도 효과인지 레짐인지 가른다.
  P2 수요누적 : 휴장이 길수록 재개일 거래량이 더 많은가. '못 낸 주문이 쌓인다'는
                해석의 직접 검정.
  P3 지속/반전: 시가 갭이 이후 며칠간 유지되는가 되돌려지는가.
                유지되면 정보 반영, 되돌려지면 유동성·주문불균형.
  P4 위험보상 : 변동성이 클수록 커지는가 (주말 보유 리스크 프리미엄 가설).
  P5 방향성   : 오른 종목과 내린 종목 중 어느 쪽에서 나오는가.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from run_regime import load_clean
from run_closure import market_calendar
from run_friday import tstat
from frictions import limit_up
from run_causal import ols

MIN_VAL, MIN_VALMA, MIN_PRICE = 1e9, 3e8, 1000


def wide_panel(d, horizon=5):
    """전 종목 패널 (RVOL 전 구간). 시장 달력으로 휴장일수를 정확히 잰다."""
    mkt = market_calendar(d)
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(20, min_periods=20).mean().shift(1))
    d["vol_ma"] = g["volume"].transform(
        lambda s: s.rolling(20, min_periods=20).mean().shift(1))
    d["rvol"] = d["val"] / d["val_ma"]
    d["p_close"] = g["close"].shift(1)
    d["ret"] = d["close"] / d["p_close"] - 1
    d["atr_pct"] = g.apply(
        lambda x: ((x["high"] - x["low"]) / x["close"]).rolling(20, min_periods=20).mean(),
        include_groups=False).reset_index(level=0, drop=True)
    d["n_open"] = g["open"].shift(-1)
    d["n_close"] = g["close"].shift(-1)
    d["n_vol"] = g["volume"].shift(-1)
    d["n_date"] = g["date"].shift(-1)
    # 재개 후 h일 누적 (반전 검정용)
    for h in (1, 2, horizon):
        d[f"fwd{h}"] = g["close"].shift(-h) / g["open"].shift(-1) - 1
    d["hold"] = (d["n_date"] - d["date"]).dt.days
    d["mkt_days"] = d["date"].map(mkt)
    ok = (d["close"] >= MIN_PRICE) & (d["val"] >= MIN_VAL) & (d["val_ma"] >= MIN_VALMA) & \
         d["rvol"].notna() & d["n_open"].notna() & (d["hold"] == d["mkt_days"]) & \
         d["mkt_days"].isin([1, 2, 3])
    c = d[ok].copy()
    c["on"] = c["n_open"] / c["close"] - 1
    c["rel_vol_next"] = c["n_vol"] / c["vol_ma"]
    c = c[c["on"].abs() < 0.35]
    return c


def slope_by(c, key, labels=None):
    """구간별 '휴장 1일 vs 3일' 비교로 일수당 기울기 추정."""
    rows = []
    for k, g in c.groupby(key, observed=True):
        d1 = g[g["mkt_days"] == 1]["on"]
        d3 = g[g["mkt_days"] == 3]["on"]
        if len(d1) < 200 or len(d3) < 100:
            continue
        rows.append(dict(구간=k, n1=len(d1), n3=len(d3),
                         평일1일=d1.mean(), 주말3일=d3.mean(),
                         배수=d3.mean() / d1.mean() if d1.mean() else np.nan,
                         일수당_1일=d1.mean(), 일수당_3일=d3.mean() / 3,
                         비례도=(d3.mean() / 3) / d1.mean() if d1.mean() else np.nan))
    return pd.DataFrame(rows)


def main():
    d0 = load_clean()
    c = wide_panel(d0)
    pd.set_option("display.width", 240, "display.unicode.east_asian_width", True)
    fm = lambda v: f"{v:+.4f}"
    print(f"패널: {len(c):,}건 / {c['code'].nunique()}종목 / "
          f"{c['date'].nunique()}거래일\n")

    # ── P1. RVOL 연속성 ──────────────────────────────────────────────
    print("=" * 78)
    print("■ P1. RVOL이 커질수록 '시간 비례'가 살아나는가")
    print("=" * 78)
    c["rvol_bin"] = pd.cut(c["rvol"], [0, .5, 1, 2, 5, 10, 30, 1e9],
                           labels=["~0.5", "0.5~1", "1~2", "2~5", "5~10", "10~30", "30+"])
    t1 = slope_by(c, "rvol_bin")
    print(t1.to_string(index=False, float_format=fm))
    print("  비례도 = (3일갭/3) / 1일갭.  1.0이면 완전 비례, 0.5면 절반만 반영")
    t1.to_csv(os.path.join(RESULTS, "puzzle_rvol.csv"), index=False, encoding="utf-8-sig")

    # 상한가 마감 제외 — 전략이 실제로 매매하는 표본. 보고서 §6.2(2)가 쓰는 표다.
    c["lu"] = limit_up(c["p_close"].values, c["close"].values, c["date"].values, "KOSPI")
    t1f = slope_by(c[~c["lu"]], "rvol_bin")
    print("\n  [상한가 마감 제외 — 체결 가능 표본]")
    print(t1f.to_string(index=False, float_format=fm))
    t1f.to_csv(os.path.join(RESULTS, "puzzle_rvol_fillable.csv"),
               index=False, encoding="utf-8-sig")

    # 회귀: 휴장일수 x RVOL 상호작용
    x = c.dropna(subset=["on", "mkt_days", "rvol"]).copy()
    x["lrv"] = np.log(x["rvol"].clip(0.05, 200))
    X = np.column_stack([x["mkt_days"].values.astype(float), x["lrv"].values,
                         (x["mkt_days"].values * x["lrv"].values)])
    b, se, tt, r2 = ols(x["on"].values, X)
    print(f"\n  회귀 on = a + b1·휴장일수 + b2·log(RVOL) + b3·(휴장일수 × log RVOL)")
    print(f"    a={b[0]:+.5f}(t={tt[0]:+.2f})  b1={b[1]:+.5f}(t={tt[1]:+.2f})  "
          f"b2={b[2]:+.5f}(t={tt[2]:+.2f})  b3={b[3]:+.5f}(t={tt[3]:+.2f})")
    print("    → b3가 유의한 양수면 '휴장 효과는 RVOL이 클수록 강해진다'는 뜻")

    # ── P2. 수요 누적 ────────────────────────────────────────────────
    print()
    print("=" * 78)
    print("■ P2. 휴장이 길수록 재개일 거래량이 많은가 (미해소 수요 누적 가설)")
    print("=" * 78)
    rows = []
    for k, g in c.groupby("rvol_bin", observed=True):
        r = dict(구간=k)
        for h in (1, 3):
            s = g[g["mkt_days"] == h]["rel_vol_next"]
            if len(s) < 100: continue
            r[f"재개일 상대거래량({h}일휴장)"] = s.median()
        rows.append(r)
    t2 = pd.DataFrame(rows)
    if "재개일 상대거래량(3일휴장)" in t2 and "재개일 상대거래량(1일휴장)" in t2:
        t2["증가율"] = t2["재개일 상대거래량(3일휴장)"] / t2["재개일 상대거래량(1일휴장)"] - 1
    print(t2.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print("  → 증가율이 양수이고 RVOL이 클수록 커지면 수요 누적 해석과 맞는다")
    t2.to_csv(os.path.join(RESULTS, "puzzle_volume.csv"), index=False, encoding="utf-8-sig")

    # ── P3. 지속 vs 반전 ─────────────────────────────────────────────
    print()
    print("=" * 78)
    print("■ P3. 시가 갭이 유지되는가 되돌려지는가 (재개일 시가 기준 누적)")
    print("=" * 78)
    hi = c[c["rvol"] >= 5]
    rows = []
    for h in (1, 2, 3):
        g = hi[hi["mkt_days"] == h]
        if len(g) < 300: continue
        rows.append(dict(휴장일수=h, 건수=len(g), 시가갭=g["on"].mean(),
                         재개당일=g["fwd1"].mean(), 재개2일=g["fwd2"].mean(),
                         재개5일=g["fwd5"].mean()))
    t3 = pd.DataFrame(rows)
    print(t3.to_string(index=False, float_format=fm))
    print("  (재개N일 = 재개일 시가 대비 N일 뒤 종가. 음수면 갭을 되돌리는 중)")
    t3.to_csv(os.path.join(RESULTS, "puzzle_reversal.csv"), index=False, encoding="utf-8-sig")

    # ── P4. 변동성 ───────────────────────────────────────────────────
    print()
    print("=" * 78)
    print("■ P4. 변동성이 클수록 커지는가 (주말 리스크 프리미엄 가설)")
    print("=" * 78)
    hi = c[c["rvol"] >= 5].copy()
    hi["atr_bin"] = pd.qcut(hi["atr_pct"], 5,
                            labels=["Q1(저변동)", "Q2", "Q3", "Q4", "Q5(고변동)"])
    t4 = slope_by(hi, "atr_bin")
    print(t4.to_string(index=False, float_format=fm))
    t4.to_csv(os.path.join(RESULTS, "puzzle_vol.csv"), index=False, encoding="utf-8-sig")

    # ── P5. 방향성 ───────────────────────────────────────────────────
    print()
    print("=" * 78)
    print("■ P5. 오른 종목에서 나오는가 내린 종목에서 나오는가 (RVOL≥5)")
    print("=" * 78)
    hi = c[c["rvol"] >= 5].copy()
    hi["dir"] = pd.cut(hi["ret"], [-1, -0.05, 0, 0.05, 0.15, 1],
                       labels=["-5%↓", "-5~0%", "0~+5%", "+5~15%", "+15%↑"])
    t5 = slope_by(hi, "dir")
    print(t5.to_string(index=False, float_format=fm))
    t5.to_csv(os.path.join(RESULTS, "puzzle_direction.csv"), index=False, encoding="utf-8-sig")
    return c


if __name__ == "__main__":
    main()
