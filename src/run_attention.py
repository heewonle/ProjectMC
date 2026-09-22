# -*- coding: utf-8 -*-
"""주목도 가설의 가격 데이터 검정 (2015~2026).

§4.17에서 '주말 프리미엄은 당일 상승폭에 비례한다'는 구조를 확인했고, 그것을
'주목도' 해석으로 설명했다. 그러나 주목도를 직접 재지 못했다.

검색량·뉴스·게시글 데이터는 접근이 막혀 있다(§6 참조). 대신 주목도 가설이
가격 데이터만으로도 내놓는 **반증 가능한 예측 세 가지**를 검정한다.

  A1 신선도 : 이목을 끈 시점이 휴장 직전일수록 프리미엄이 커야 한다.
              같은 크기의 상승이라도 '오늘' 난 것과 '사흘 전' 난 것은 달라야 한다.
              순수 시간 효과라면 차이가 없어야 한다.
  A2 의외성 : 조용하다가 갑자기 튄 종목(뉴스성)이, 며칠째 오르던 종목(이미 알려짐)보다
              커야 한다.
  A3 감쇠   : 상승 시점이 멀어질수록 프리미엄이 단조 감소해야 한다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from run_regime import load_clean
from run_closure import market_calendar
from frictions import limit_up
from run_causal import ols
from run_friday import tstat


def panel(d, lookback=5):
    mkt = market_calendar(d)
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(20, min_periods=20).mean().shift(1))
    d["rvol"] = d["val"] / d["val_ma"]
    d["p_close"] = g["close"].shift(1)
    d["ret"] = d["close"] / d["p_close"] - 1
    # 직전 lookback일 각각의 수익률
    for k in range(1, lookback + 1):
        d[f"ret_lag{k}"] = g["ret"].shift(k)
    d["run5"] = g["close"].transform(lambda s: s / s.shift(5) - 1)
    d["n_open"] = g["open"].shift(-1)
    d["n_date"] = g["date"].shift(-1)
    d["hold"] = (d["n_date"] - d["date"]).dt.days
    d["mkt_days"] = d["date"].map(mkt)
    ok = (d["close"] >= 1000) & (d["val"] >= 1e9) & (d["val_ma"] >= 3e8) & \
         d["rvol"].notna() & d["n_open"].notna() & (d["hold"] == d["mkt_days"]) & \
         d["mkt_days"].isin([1, 3]) & d[f"ret_lag{lookback}"].notna()
    c = d[ok].copy()
    c["on"] = c["n_open"] / c["close"] - 1
    c = c[c["on"].abs() < 0.35]
    c["lu"] = limit_up(c["p_close"].values, c["close"].values, c["date"].values, "KOSPI")
    return c[~c["lu"]].copy()


def prem(g):
    """주말 프리미엄 = 3일 휴장 평균 − 1일 휴장 평균."""
    d1 = g[g["mkt_days"] == 1]["on"]
    d3 = g[g["mkt_days"] == 3]["on"]
    if len(d1) < 150 or len(d3) < 60:
        return None
    return dict(n1=len(d1), n3=len(d3), 평일=d1.mean(), 주말=d3.mean(),
                프리미엄=d3.mean() - d1.mean(),
                t=tstat(d3.groupby(g.loc[d3.index, "date"]).mean()))


def main():
    c = panel(load_clean())
    pd.set_option("display.width", 240, "display.unicode.east_asian_width", True)
    fm = lambda v: f"{v:+.4f}"
    print(f"패널: {len(c):,}건 / {c['code'].nunique()}종목\n")

    # 큰 상승(+10% 이상)이 최근 5일 중 언제 났는가
    lags = ["ret"] + [f"ret_lag{k}" for k in range(1, 6)]
    R = c[lags].values
    big = R >= 0.10
    has = big.any(axis=1)
    c["spike_age"] = np.where(has, big.argmax(axis=1), -1)   # 0=당일, 1=하루전 …
    c["spike_size"] = np.where(has, R[np.arange(len(R)), big.argmax(axis=1)], np.nan)

    print("=" * 78)
    print("■ A1/A3. 이목을 끈 시점이 휴장에서 멀어질수록 프리미엄이 줄어드는가")
    print("=" * 78)
    rows = []
    for a in range(0, 5):
        g = c[c["spike_age"] == a]
        r = prem(g)
        if r:
            rows.append(dict(상승시점=f"{a}일 전" if a else "당일", **r,
                             평균상승폭=g["spike_size"].mean()))
    t1 = pd.DataFrame(rows)
    print(t1.to_string(index=False, float_format=fm))
    print("  (+10% 이상 상승이 최근 5일 중 언제 있었는지로 분류. 상승폭은 구간 간 비슷해야 비교 가능)")
    t1.to_csv(os.path.join(RESULTS, "attention_freshness.csv"), index=False, encoding="utf-8-sig")

    # 회귀로 확인
    x = c[c["spike_age"] >= 0].copy()
    x["wknd"] = (x["mkt_days"] >= 3).astype(float)
    X = np.column_stack([x["wknd"], x["spike_age"], x["wknd"] * x["spike_age"],
                         x["spike_size"], x["wknd"] * x["spike_size"]])
    b, se, tt, r2 = ols(x["on"].values, X)
    print(f"\n  회귀: on = a + b1·주말 + b2·경과일 + b3·(주말×경과일) + b4·상승폭 + b5·(주말×상승폭)")
    print(f"    b1={b[1]:+.5f}(t={tt[1]:+.2f})  b2={b[2]:+.5f}(t={tt[2]:+.2f})  "
          f"**b3={b[3]:+.5f}(t={tt[3]:+.2f})**  b4={b[4]:+.4f}(t={tt[4]:+.2f})  "
          f"b5={b[5]:+.4f}(t={tt[5]:+.2f})")
    print("    b3가 유의한 음수면 '주말 프리미엄은 상승이 오래될수록 줄어든다' = 주목도 감쇠")

    # ── A2 의외성 ────────────────────────────────────────────────────
    print()
    print("=" * 78)
    print("■ A2. 조용하다가 튄 종목(의외성) vs 며칠째 오르던 종목(이미 알려짐)")
    print("=" * 78)
    s = c[(c["ret"] >= 0.10)].copy()          # 당일 +10% 이상만
    s["prior4"] = s[[f"ret_lag{k}" for k in range(1, 5)]].sum(axis=1)
    s["kind"] = pd.cut(s["prior4"], [-1, -0.05, 0.05, 0.20, 1],
                       labels=["직전 하락", "조용 (의외성↑)", "완만 상승", "이미 급등 중"])
    rows = []
    for k, g in s.groupby("kind", observed=True):
        r = prem(g)
        if r:
            rows.append(dict(직전4일=k, **r, 당일상승=g["ret"].mean()))
    t2 = pd.DataFrame(rows)
    print(t2.to_string(index=False, float_format=fm))
    t2.to_csv(os.path.join(RESULTS, "attention_surprise.csv"), index=False, encoding="utf-8-sig")

    # ── 대조: 같은 검정을 평범한 종목에 ──────────────────────────────
    print()
    print("=" * 78)
    print("■ 대조군. 당일 상승이 작은 종목(0~3%)에서는 신선도가 무관해야 한다")
    print("=" * 78)
    q = c[(c["ret"].between(0, 0.03)) & (c["spike_age"] >= 0)]
    rows = []
    for a in range(0, 5):
        r = prem(q[q["spike_age"] == a])
        if r:
            rows.append(dict(상승시점=f"{a}일 전" if a else "당일", **r))
    print(pd.DataFrame(rows).to_string(index=False, float_format=fm))
    return c


if __name__ == "__main__":
    main()
