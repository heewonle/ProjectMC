# -*- coding: utf-8 -*-
"""당일 매수·매도로 +3%를 노릴 때 — 무엇이 되고 무엇이 안 되는가.

목표: 당일 시가 매수 -> 당일 청산, 회당 +3%.

출발점이 불리하다. 한국 주식의 **시가->종가 기저선이 -0.1787%**(중앙 -0.3322%,
양수 43.2%)다. 당일 매매는 평균적으로 지는 쪽에서 시작한다.

시가 시점에 알 수 있는 신호만 쓴다. 당일 거래대금(RVOL)은 **시가에 모른다** —
ProjectUS 에서 두 번 당한 선별 룩어헤드다.

시가 갭이 유일하게 쓸 만한 신호다(전일 RVOL 은 전 구간 음수).
  갭 -5%↓ : +3% 터치 71.1%, 장중 평균 +0.776%, 중앙 +0.768%
  갭 +10%↑: +3% 터치 60.2%, 장중 평균 -3.197%

**순서 문제가 이 검정의 급소다.** 일봉의 고가·저가만으로는 목표와 손절 중
무엇이 먼저 닿았는지 알 수 없다. 목표가 먼저라고 가정하면 결과가 부풀려진다.
그래서 두 가지로 낸다.
  (a) 비관 가정 — 둘 다 닿으면 손절이 먼저
  (b) 시간봉 판정 — 실제 봉 순서로 확인 (2023~2026 구간만 가능)
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, RAW_H
from engine import TAX, FEE_BUY, FEE_SELL
from run_regime import load_clean, RVOL_WIN, MIN_PRICE, MIN_VALMA
from run_friday import tstat

SLIP = 0.0010          # 편도 — 장중 시장가라 동시호가보다 불리하다


def panel():
    d = load_clean().sort_values(["code", "date"])
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean().shift(1))
    d["p_close"] = g["close"].shift(1)
    d["ret"] = d["close"] / d["p_close"] - 1
    d["pr_ret"] = g["ret"].shift(1)
    d = d[(d["p_close"] >= MIN_PRICE) & (d["val_ma"] >= MIN_VALMA) &
          d["val_ma"].notna() & (d["open"] > 0)].copy()
    d["liq"] = d["val_ma"] >= d.groupby("date")["val_ma"].transform("median")
    d = d[d["liq"]].copy()
    d["gap"] = d["open"] / d["p_close"] - 1
    d["intra"] = d["close"] / d["open"] - 1
    d["up"] = d["high"] / d["open"] - 1
    d["dn"] = d["low"] / d["open"] - 1
    d["tax"] = d["date"].dt.year.map(TAX).fillna(0.0020)
    return d


def simulate(x, target, stop, order="pessimistic"):
    """시가 매수 -> 목표/손절/종가 중 먼저 닿는 곳에서 청산.

    order='pessimistic' : 둘 다 닿으면 손절이 먼저 (하한)
    order='optimistic'  : 둘 다 닿으면 목표가 먼저 (상한, 참고용)
    """
    hit_t = x["up"].values >= target
    hit_s = (x["dn"].values <= -stop) if stop else np.zeros(len(x), bool)
    r = np.where(hit_t, target, x["intra"].values)
    if stop:
        both = hit_t & hit_s
        only_s = hit_s & ~hit_t
        r = np.where(only_s, -stop, r)
        if order == "pessimistic":
            r = np.where(both, -stop, r)
        # optimistic 이면 목표값 유지
    cost = 2 * SLIP + FEE_BUY + FEE_SELL + x["tax"].values
    return pd.Series(r - cost, index=x.index)


def summarize(net, dates, label, extra=None):
    """**일별 균등 배분**으로 집계한다.

    건별 평균과 일별 평균이 갈리는 경우가 있다. 갭 -5%↓ 는 건별 +0.3094% 인데
    일별로는 -0.5915% 다 — 후보가 몰린 날(급락장)이 건별 평균을 끌어올린 것이다.
    10만원 계좌는 하루 자본을 그날 후보에 나눠 넣으므로 **일별**이 맞다.
    건별로 세면 '무한한 자본'을 가정하는 셈이다.
    """
    s = net.groupby(dates).mean()
    if len(s) < 30:
        return None
    yrs = (s.index.max() - s.index.min()).days / 365.25
    eq = (1 + s).cumprod()
    out = dict(전략=label, 건수=len(net), 매매일=len(s),
               일평균종목=len(net) / len(s),
               회당=s.mean(), 건별=net.mean(), t값=tstat(s), 승률=(s > 0).mean(),
               연환산=eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan,
               MDD=(eq / eq.cummax() - 1).min())
    if extra:
        out.update(extra)
    return out


def show(t):
    v = t.copy()
    v["일평균종목"] = t["일평균종목"].map(lambda x: f"{x:.1f}")
    v["회당"] = t["회당"].map(lambda x: f"{x*100:+.3f}%")
    if "건별" in v:
        v["건별"] = t["건별"].map(lambda x: f"{x*100:+.3f}%")
    v["t값"] = t["t값"].map(lambda x: f"{x:+.2f}")
    v["승률"] = t["승률"].map(lambda x: f"{x*100:.1f}%")
    v["연환산"] = t["연환산"].map(lambda x: f"{x*100:+.1f}%")
    v["MDD"] = t["MDD"].map(lambda x: f"{x*100:.1f}%")
    print(v.to_string(index=False))


def hourly_order(x, target, stop):
    """시간봉으로 목표·손절 도달 순서를 실제로 판정한다 (2023~2026)."""
    hp = os.path.join(RAW_H, "hourly.parquet")
    if not os.path.exists(hp):
        return None
    b = pd.read_parquet(hp)
    b["date"] = pd.to_datetime(b["ts"]).dt.tz_localize(None).dt.normalize() \
        if "ts" in b else pd.to_datetime(b["date"])
    key = x[["code", "date", "open", "intra", "tax"]].copy()
    m = b.merge(key, on=["code", "date"], how="inner", suffixes=("", "_d"))
    if not len(m):
        return None
    m = m.sort_values(["code", "date", "ts" if "ts" in m else "date"])
    # 일봉 시가 기준 재스케일 (ProjectMC 함정 4)
    first = m.groupby(["code", "date"]).head(1)[["code", "date", "open"]]
    first = first.rename(columns={"open": "b_open"})
    m = m.merge(first, on=["code", "date"], how="left")
    sc = m["open_d"] / m["b_open"]
    ok = sc.between(0.9, 1.1)
    for c in ("open", "high", "low", "close"):
        m[c] = m[c] * sc
    m = m[ok]
    m["r_hi"] = m["high"] / m["open_d"] - 1
    m["r_lo"] = m["low"] / m["open_d"] - 1
    res = []
    for (cd, dt_), g in m.groupby(["code", "date"], sort=False):
        out = None
        for _, r in g.iterrows():
            t_hit = r["r_hi"] >= target
            s_hit = (r["r_lo"] <= -stop) if stop else False
            if t_hit and s_hit:
                out = -stop          # 같은 봉 안에서는 여전히 알 수 없다 -> 비관
                break
            if s_hit:
                out = -stop; break
            if t_hit:
                out = target; break
        if out is None:
            out = g["intra"].iloc[0]
        res.append(dict(code=cd, date=dt_, r=out, tax=g["tax"].iloc[0]))
    return pd.DataFrame(res)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220, "display.unicode.east_asian_width", True)
    d = panel()
    print(f"패널 {len(d):,}건 / {d['code'].nunique():,}종목 / "
          f"{d['date'].min().date()}~{d['date'].max().date()}")
    print(f"  기저선 시가->종가 {d['intra'].mean()*100:+.4f}% "
          f"(중앙 {d['intra'].median()*100:+.4f}%, 양수 {(d['intra']>0).mean():.1%})")
    print(f"  비용: 왕복 마찰 {2*SLIP*100:.2f}% + 수수료 {(FEE_BUY+FEE_SELL)*100:.3f}% "
          f"+ 증권거래세 평균 {d['tax'].mean()*100:.3f}%")

    sets = [("갭 -5%↓", d[d["gap"] <= -0.05]),
            ("갭 -5~-2%", d[d["gap"].between(-0.05, -0.02)]),
            ("갭 -2%↓ 전체", d[d["gap"] <= -0.02]),
            ("전일 -10%↓", d[d["pr_ret"] <= -0.10]),
            ("전체(무필터)", d)]

    print()
    print("=" * 112)
    print("■ 1. +3% 목표, 손절 없음 (목표 미달 시 종가 청산)")
    print("=" * 112)
    rows = []
    for lab, x in sets:
        if len(x) < 2000:
            continue
        net = simulate(x, 0.03, None)
        r = summarize(net, x["date"], lab,
                      dict(터치율=(x["up"] >= 0.03).mean()))
        if r:
            rows.append(r)
    t1 = pd.DataFrame(rows)
    t1["터치율"] = t1["터치율"].map(lambda x: f"{x*100:.1f}%")
    show(t1.drop(columns=["터치율"]).assign(터치율=t1["터치율"]))

    print()
    print("=" * 112)
    print("■ 2. +3% 목표 + 손절 (둘 다 닿으면 손절이 먼저 — 비관 가정)")
    print("=" * 112)
    rows = []
    x = d[d["gap"] <= -0.05]
    for stop in (0.02, 0.03, 0.05, 0.10):
        net = simulate(x, 0.03, stop, "pessimistic")
        r = summarize(net, x["date"], f"갭-5%↓ 목표3% 손절{stop*100:.0f}%")
        if r:
            rows.append(r)
        net = simulate(x, 0.03, stop, "optimistic")
        r = summarize(net, x["date"], f"  (낙관 가정 상한)")
        if r:
            rows.append(r)
    t2 = pd.DataFrame(rows)
    show(t2)
    print("  비관과 낙관 사이 어딘가가 진실이다. 격차가 크면 일봉으로는 판정 불가.")

    print()
    print("=" * 112)
    print("■ 3. 목표 수준별 (갭 -5%↓, 손절 없음)")
    print("=" * 112)
    rows = []
    for tg in (0.01, 0.02, 0.03, 0.05, 0.10):
        net = simulate(x, tg, None)
        r = summarize(net, x["date"], f"목표 {tg*100:.0f}%",
                      dict(터치율=(x["up"] >= tg).mean()))
        if r:
            rows.append(r)
    t3 = pd.DataFrame(rows)
    tr = t3.pop("터치율")
    show(t3.assign(터치율=tr.map(lambda z: f"{z*100:.1f}%")))

    for nm, t in (("target3_nostop", t1), ("target3_stop", t2), ("target3_levels", t3)):
        t.to_csv(os.path.join(RESULTS, f"{nm}.csv"), index=False, encoding="utf-8-sig")
    print()
    print("  저장: results/target3_*.csv")


if __name__ == "__main__":
    main()
