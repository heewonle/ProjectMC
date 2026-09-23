# -*- coding: utf-8 -*-
"""조합 검정 — 인과 변수로 직접 선별하면 나아지는가 (한국).

지금까지 60종을 따로따로 검정했다. 여기서는 **결과들을 엮어서** 본다.
출발점은 한 가지 어긋남이다.

  · 휴장 프리미엄의 **선별 변수**는 RVOL(거래대금 급증)이다.
  · 그런데 §6.2에서 밝혀진 **인과 변수**는 '당일등락 × 휴장'과 '직전 추세'다.
    교차항 한국 +2.17%p(t=7.4), 미국 +1.17%p(t=4.4).
    그리고 프리미엄이 나오려면 큰 당일 상승과 우호적 직전 추세가 **둘 다** 필요하다.

RVOL 은 인과 변수의 **대리변수**일 뿐이다. 인과 변수로 직접 고르면 더 나아야
정상이다. 안 나아지면 RVOL 이 뭔가 다른 것도 잡고 있다는 뜻이고, 그것도 결과다.

검정
  X1 선별 변수 비교 — RVOL / 당일등락 / 당일등락×추세 / RVOL+등락 결합
  X2 조건부 평균회귀 — 2025 연구는 평균회귀가 **저변동성에서만** 작동한다고 한다.
     §4.5에서 비용 전에만 살아있던 볼린저·RSI 를 변동성으로 쪼갠다.
  X3 빈도 감축 — 약한 신호를 AND 로 묶어 빈도를 줄이면 비용을 넘기는가.
     Chen(2019)은 2005년 이후 204개 이상현상의 롱숏 순수익이 월 -1bp,
     조합해도 0~20bp 라고 보고했다. 그 벽을 넘는지 본다.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
from run_regime import load_clean, RVOL_WIN, MIN_PRICE, MIN_VAL, MIN_VALMA
from run_friday import tstat
from run_friday_final import market_calendar
from frictions import limit_up

SLIP = 0.0005          # 휴장 전략과 동일 가정 (동시호가라 스프레드 0, 잔여마찰만)


def panel():
    """휴장일 매매용 넓은 패널 — RVOL 상위로 자르지 않는다."""
    d = load_clean()
    mkt = market_calendar(d)
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)

    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean().shift(1))
    d["rvol"] = d["val"] / d["val_ma"]
    d["span"] = g["date"].transform(lambda s: (s - s.shift(RVOL_WIN)).dt.days)
    d["p_close"] = g["close"].shift(1)
    d["ret"] = d["close"] / d["p_close"] - 1
    # 직전 4일 추세 (§6.2의 '추세 증폭' 변수)
    d["trend4"] = g["close"].transform(lambda s: s.shift(1) / s.shift(5) - 1)
    # 20일 변동성 (X2 조건부 검정용)
    d["vol20"] = g["ret"].transform(
        lambda s: s.rolling(20, min_periods=20).std().shift(1))
    d["n_open"] = g["open"].shift(-1)
    d["n_date"] = g["date"].shift(-1)

    ok = (d["close"] >= MIN_PRICE) & (d["val"] >= MIN_VAL) & (d["val_ma"] >= MIN_VALMA) & \
         d["rvol"].notna() & d["n_open"].notna() & (d["span"] <= 34)
    c = d[ok].copy()
    c["hold"] = (c["n_date"] - c["date"]).dt.days
    c["mkt_days"] = c["date"].map(mkt)
    c = c[c["hold"] == c["mkt_days"]]
    c["on"] = c["n_open"] / c["close"] - 1
    c = c[c["on"].abs() < 0.35]
    c["lu"] = limit_up(c["p_close"].values, c["close"].values, c["date"].values, "KOSPI")
    c = c[~c["lu"]].copy()
    c["tax"] = c["date"].dt.year.map(TAX).fillna(0.0020)
    return c


def net(x, slip=SLIP):
    buy = x["close"].values * (1 + slip) * (1 + FEE_BUY)
    sell = x["n_open"].values * (1 - slip) * (1 - FEE_SELL - x["tax"].values)
    return sell / buy - 1


def strat(c, key, topn=10, ascending=False, label=""):
    """key 상위 topn 종목을 휴장 전날 종가에 매수."""
    x = c.dropna(subset=[key]).copy()
    x["rk"] = x.groupby("date")[key].rank(ascending=ascending, method="first")
    x = x[x["rk"] <= topn]
    s = x.assign(net=net(x)).groupby("date")["net"].mean()
    if len(s) < 50:
        return None
    yrs = (s.index.max() - s.index.min()).days / 365.25
    return dict(선별=label or key, 매매=len(s), 연평균=len(s) / yrs,
                회당=s.mean(), t값=tstat(s), 승률=(s > 0).mean(),
                연환산=(1 + s).prod() ** (1 / yrs) - 1,
                MDD=((1 + s).cumprod() / (1 + s).cumprod().cummax() - 1).min())


def show(t):
    v = t.copy()
    v["연평균"] = t["연평균"].map(lambda x: f"{x:.0f}회")
    v["회당"] = t["회당"].map(lambda x: f"{x*100:+.4f}%")
    v["t값"] = t["t값"].map(lambda x: f"{x:+.2f}")
    v["승률"] = t["승률"].map(lambda x: f"{x*100:.1f}%")
    v["연환산"] = t["연환산"].map(lambda x: f"{x*100:+.1f}%")
    v["MDD"] = t["MDD"].map(lambda x: f"{x*100:.1f}%")
    print(v.to_string(index=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 230, "display.unicode.east_asian_width", True)
    c = panel()
    sig = c[c["mkt_days"] >= 2].copy()
    print(f"패널 {len(c):,}건 / 휴장일 후보 {len(sig):,}건 / "
          f"{sig['date'].nunique()}매매일 ({sig['date'].min().date()}~{sig['date'].max().date()})")

    # ── X1. 선별 변수 비교 ───────────────────────────────────────────
    print()
    print("=" * 100)
    print("■ X1. 선별 변수를 바꾸면 — RVOL vs 인과 변수")
    print("=" * 100)
    s = sig.copy()
    s["z_ret"] = s.groupby("date")["ret"].transform(
        lambda v: (v - v.mean()) / v.std() if v.std() else 0)
    s["z_rvol"] = s.groupby("date")["rvol"].transform(
        lambda v: (np.log(v.clip(0.05, 200)) - np.log(v.clip(0.05, 200)).mean())
        / np.log(v.clip(0.05, 200)).std() if v.std() else 0)
    s["z_trend"] = s.groupby("date")["trend4"].transform(
        lambda v: (v - v.mean()) / v.std() if v.std() else 0)
    s["combo_rt"] = s["z_ret"] + s["z_trend"]          # 당일등락 + 직전추세
    s["combo_all"] = s["z_rvol"] + s["z_ret"] + s["z_trend"]
    rows = [
        strat(s, "rvol", label="RVOL (현행)"),
        strat(s, "ret", label="당일등락"),
        strat(s, "trend4", label="직전4일 추세"),
        strat(s, "combo_rt", label="당일등락 + 추세 (인과 변수)"),
        strat(s, "combo_all", label="RVOL + 등락 + 추세"),
    ]
    t1 = pd.DataFrame([r for r in rows if r])
    show(t1)
    print("  §6.2 인과: 프리미엄은 '큰 당일 상승 × 우호적 직전 추세'에서 나온다.")
    print("  RVOL 은 그 대리변수일 뿐이므로, 직접 고르면 더 나아야 정상이다.")

    # 교차 조건 — 둘 다 만족하는 경우만
    print()
    print("  [교차 조건: RVOL 상위 + 당일등락 상위를 동시에 만족]")
    rows = []
    for rv_n, rt_n in ((20, 100), (20, 50), (50, 50), (100, 20)):
        x = s.copy()
        x["rk_rv"] = x.groupby("date")["rvol"].rank(ascending=False, method="first")
        x["rk_rt"] = x.groupby("date")["ret"].rank(ascending=False, method="first")
        y = x[(x["rk_rv"] <= rv_n) & (x["rk_rt"] <= rt_n)]
        y = y.sort_values(["date", "rk_rv"]).groupby("date").head(10)
        if y["date"].nunique() < 50:
            continue
        ss = y.assign(net=net(y)).groupby("date")["net"].mean()
        yrs = (ss.index.max() - ss.index.min()).days / 365.25
        rows.append(dict(선별=f"RVOL 상위{rv_n} ∩ 등락 상위{rt_n}", 매매=len(ss),
                         연평균=len(ss) / yrs, 회당=ss.mean(), t값=tstat(ss),
                         승률=(ss > 0).mean(),
                         연환산=(1 + ss).prod() ** (1 / yrs) - 1,
                         MDD=((1 + ss).cumprod() / (1 + ss).cumprod().cummax() - 1).min()))
    t1b = pd.DataFrame(rows)
    show(t1b)

    # ── X2. 조건부 평균회귀 ──────────────────────────────────────────
    print()
    print("=" * 100)
    print("■ X2. 평균회귀는 저변동성에서만 작동하는가 (2025 연구 주장)")
    print("=" * 100)
    print("  §4.5에서 비용 전에만 살아있던 것을 20일 변동성 3분위로 쪼갠다.")
    d2 = c.copy()
    g2 = d2.sort_values(["code", "date"]).groupby("code", sort=False)
    d2["ma20"] = g2["close"].transform(lambda x: x.rolling(20, min_periods=20).mean())
    d2["sd20"] = g2["close"].transform(lambda x: x.rolling(20, min_periods=20).std())
    d2["bb_low"] = d2["ma20"] - 2 * d2["sd20"]
    d2["n_close"] = g2["close"].shift(-1)
    d2 = d2.dropna(subset=["bb_low", "n_close", "vol20"])
    d2["liq"] = d2["val_ma"] >= d2.groupby("date")["val_ma"].transform("median")
    d2["vq"] = d2.groupby("date")["vol20"].transform(
        lambda v: pd.qcut(v, 3, labels=["저변동", "중", "고변동"], duplicates="drop"))
    hit = d2[(d2["close"] < d2["bb_low"]) & d2["liq"]]
    rows = []
    for q, gg in hit.groupby("vq", observed=True):
        r = gg["n_close"] / gg["close"] - 1
        cost = 2 * 0.0010 + FEE_BUY + FEE_SELL + gg["tax"]
        s0 = r.groupby(gg["date"]).mean()
        s1 = (r - cost).groupby(gg["date"]).mean()
        rows.append(dict(변동성=q, 건수=len(gg), 비용전=s0.mean(), 비용전t=tstat(s0),
                         비용후=s1.mean(), 비용후t=tstat(s1)))
    t2 = pd.DataFrame(rows)
    v = t2.copy()
    for k in ("비용전", "비용후"):
        v[k] = t2[k].map(lambda x: f"{x*100:+.4f}%")
    for k in ("비용전t", "비용후t"):
        v[k] = t2[k].map(lambda x: f"{x:+.2f}")
    print(v.to_string(index=False))

    # ── X3. 빈도 감축 ────────────────────────────────────────────────
    print()
    print("=" * 100)
    print("■ X3. 빈도를 줄이면 비용을 넘기는가 — 휴장일수별")
    print("=" * 100)
    rows = []
    for md in (2, 3, 4):
        x = sig[sig["mkt_days"] >= md].copy()
        x["rk"] = x.groupby("date")["rvol"].rank(ascending=False, method="first")
        y = x[x["rk"] <= 10]
        if y["date"].nunique() < 40:
            continue
        ss = y.assign(net=net(y)).groupby("date")["net"].mean()
        yrs = (ss.index.max() - ss.index.min()).days / 365.25
        rows.append(dict(조건=f"휴장 {md}일 이상", 매매=len(ss), 연평균=len(ss) / yrs,
                         회당=ss.mean(), t값=tstat(ss), 승률=(ss > 0).mean(),
                         연환산=(1 + ss).prod() ** (1 / yrs) - 1,
                         MDD=((1 + ss).cumprod() / (1 + ss).cumprod().cummax() - 1).min()))
    t3 = pd.DataFrame(rows)
    v = t3.copy()
    v["연평균"] = t3["연평균"].map(lambda x: f"{x:.0f}회")
    v["회당"] = t3["회당"].map(lambda x: f"{x*100:+.4f}%")
    v["t값"] = t3["t값"].map(lambda x: f"{x:+.2f}")
    v["승률"] = t3["승률"].map(lambda x: f"{x*100:.1f}%")
    v["연환산"] = t3["연환산"].map(lambda x: f"{x*100:+.1f}%")
    v["MDD"] = t3["MDD"].map(lambda x: f"{x*100:.1f}%")
    print(v.to_string(index=False))
    print("  회당 수익이 커져도 빈도가 줄면 연환산은 떨어질 수 있다.")
    print("  '비용을 넘긴다'와 '연 수익이 커진다'는 다른 문제다.")

    for nm, t in (("combine_selector", t1), ("combine_cross", t1b),
                  ("combine_meanrev_vol", t2), ("combine_frequency", t3)):
        t.to_csv(os.path.join(RESULTS, f"{nm}.csv"), index=False, encoding="utf-8-sig")
    print()
    print("  저장: results/combine_*.csv")


if __name__ == "__main__":
    main()
