# -*- coding: utf-8 -*-
"""지수 + 위험관리 — '일정 수익률 유지'의 진짜 답은 여기 있다.

§run_factors 에서 팩터 12종이 전부 지수 보유(KOSPI 연 11.4%, 샤프 0.56)에
졌다. 그렇다면 종목을 고르는 쪽이 아니라 **지수를 들고 위험을 관리하는 쪽**을
봐야 한다.

**먼저 짚을 것 — 수익률은 목표로 잡을 수 없다.**
  통제 가능한 것은 변동성이지 수익률이 아니다. "연 10% 유지"를 목표로 삼으면
  못 지키는 해에 레버리지를 키우게 되고, 그게 파산 경로다. 반대로
  "연 변동성 12% 유지"는 실제로 지킬 수 있다 — 변동성은 예측 가능하기
  때문이다(변동성 군집). 이 절은 그 차이를 수치로 보여준다.

검정 대상
  1. 매수보유              KOSPI / KOSDAQ
  2. 추세추종              200일 이동평균 위에서만 보유 (Faber 2007)
  3. 시계열 모멘텀         12개월 수익률 > 0 일 때만 보유 (Moskowitz 2012)
  4. 변동성 타겟팅         목표 변동성에 맞춰 비중 조절
  5. 계절성                Halloween(11~4월), 월말월초
  6. 조합                  추세추종 + 변동성 타겟
  7. 휴장 프리미엄과의 조합

비용
  지수 ETF 를 가정한다. 국내 주식형 ETF 는 증권거래세가 없다.
  편도 마찰 0.05% + 수수료 0.015%. 매매 횟수가 적어 비용 영향이 작다.

**지수는 배당을 뺀 가격지수다.** KOSPI 배당수익률이 약 2%이므로 실제
총수익은 여기 나온 것보다 연 2%p 정도 높다. 전략 간 비교에는 영향이 없다
(모두 같은 지수를 쓴다). 절대 수준을 볼 때만 감안할 것.
"""
import os, sys, math
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from run_friday import tstat
from benchmarks import index_series

COST = 0.0005 + 0.00015      # 편도 마찰 + 수수료 (ETF, 증권거래세 없음)
START = "2015-01-01"


def load_idx(name):
    s = index_series(name, start=START.replace("-", ""))
    s = s[s.index >= START]
    return s.astype(float)


def apply_weights(px, w, cost=COST):
    """비중 시계열 w(0~1, 전일까지 정보로 결정)로 운용했을 때의 순수익.

    비중이 바뀐 만큼만 비용을 낸다. 안 바꾸면 비용이 0이다.
    """
    r = px.pct_change().fillna(0.0)
    w = w.reindex(px.index).ffill().fillna(0.0).clip(0, 3)
    w = w.shift(1).fillna(0.0)                 # **전일 신호로 당일 보유**
    turn = w.diff().abs().fillna(w.abs())
    return w * r - turn * cost


def stats(net, label, extra=None):
    s = net.dropna()
    if len(s) < 250:
        return None
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    eq = (1 + s).cumprod()
    ann = eq.iloc[-1] ** (1 / yrs) - 1
    vol = s.std() * math.sqrt(252)
    out = dict(전략=label, 연환산=ann, 연변동성=vol,
               샤프=ann / vol if vol else np.nan,
               MDD=(eq / eq.cummax() - 1).min(),
               최악연=s.groupby(s.index.year).apply(lambda t: (1 + t).prod() - 1).min(),
               양수연비율=(s.groupby(s.index.year).apply(
                   lambda t: (1 + t).prod() - 1) > 0).mean(),
               자산10만=100_000 * eq.iloc[-1])
    if extra:
        out.update(extra)
    return out


def show(t):
    v = t.copy()
    for c in ("연환산", "연변동성", "MDD", "최악연", "양수연비율", "노출"):
        if c in v:
            v[c] = t[c].map(lambda z: f"{z*100:.1f}%")
    v["샤프"] = t["샤프"].map(lambda z: f"{z:+.2f}")
    if "자산10만" in v:
        v["자산10만"] = t["자산10만"].map(lambda z: f"{z:,.0f}")
    print(v.to_string(index=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 210, "display.unicode.east_asian_width", True)
    ks, kq = load_idx("KOSPI"), load_idx("KOSDAQ")
    print(f"■ 지수 + 위험관리  {ks.index.min().date()} ~ {ks.index.max().date()} "
          f"({(ks.index[-1]-ks.index[0]).days/365.25:.1f}년)")
    print(f"  비용 편도 {COST*100:.3f}% (ETF, 증권거래세 없음). "
          f"지수는 배당 제외 가격지수 — 실제 총수익은 연 2%p 가량 높다.")

    rows = []
    for nm, px in (("KOSPI", ks), ("KOSDAQ", kq)):
        one = pd.Series(1.0, index=px.index)
        r = stats(apply_weights(px, one), f"{nm} 매수보유", dict(노출=1.0))
        if r:
            rows.append(r)

    # ── 추세추종 ─────────────────────────────────────────────────────
    for nm, px in (("KOSPI", ks), ("KOSDAQ", kq)):
        for win in (120, 200):
            ma = px.rolling(win).mean()
            w = (px > ma).astype(float)
            r = stats(apply_weights(px, w), f"{nm} {win}일선 위에서만",
                      dict(노출=w.mean()))
            if r:
                rows.append(r)
        # 시계열 모멘텀 (12개월 수익률 > 0)
        w = (px / px.shift(252) - 1 > 0).astype(float)
        r = stats(apply_weights(px, w), f"{nm} 12개월 모멘텀>0",
                  dict(노출=w.mean()))
        if r:
            rows.append(r)

    # ── 변동성 타겟팅 ────────────────────────────────────────────────
    for nm, px in (("KOSPI", ks),):
        rv = px.pct_change().rolling(60).std() * math.sqrt(252)
        for tgt in (0.10, 0.15):
            w = (tgt / rv).clip(0, 1.5)
            r = stats(apply_weights(px, w), f"{nm} 변동성타겟 {tgt*100:.0f}%",
                      dict(노출=w.mean()))
            if r:
                rows.append(r)
        # 조합 — 추세 위에서만, 변동성에 맞춰
        ma = px.rolling(200).mean()
        w = ((px > ma).astype(float) * (0.12 / rv)).clip(0, 1.5)
        r = stats(apply_weights(px, w), f"{nm} 200일선 + 변동성타겟 12%",
                  dict(노출=w.mean()))
        if r:
            rows.append(r)

    # ── 계절성 ───────────────────────────────────────────────────────
    for nm, px in (("KOSPI", ks),):
        m = px.index.month
        w = pd.Series(np.where((m >= 11) | (m <= 4), 1.0, 0.0), index=px.index)
        r = stats(apply_weights(px, w), f"{nm} Halloween(11~4월만)",
                  dict(노출=w.mean()))
        if r:
            rows.append(r)
        # 월말월초 (마지막 1거래일 ~ 첫 3거래일)
        dfm = pd.DataFrame(index=px.index)
        dfm["ym"] = px.index.to_period("M")
        dfm["i"] = dfm.groupby("ym").cumcount()
        dfm["n"] = dfm.groupby("ym")["i"].transform("max")
        w = pd.Series(np.where((dfm["i"] <= 2) | (dfm["i"] >= dfm["n"]), 1.0, 0.0),
                      index=px.index)
        r = stats(apply_weights(px, w), f"{nm} 월말월초만", dict(노출=w.mean()))
        if r:
            rows.append(r)

    t = pd.DataFrame(rows).sort_values("샤프", ascending=False)
    print()
    print("=" * 120)
    print("■ 1. 전략별 성과 — 샤프 순")
    print("=" * 120)
    show(t)
    print("  '노출' = 자본이 시장에 들어가 있던 비율. 낮으면 나머지는 현금이다.")

    # ── 목표 달성 가능성 ─────────────────────────────────────────────
    print()
    print("=" * 120)
    print("■ 2. '일정 수익률 유지'가 가능한가 — 목표를 수익률로 잡을 때 vs 변동성으로 잡을 때")
    print("=" * 120)
    px = ks
    rv = px.pct_change().rolling(60).std() * math.sqrt(252)
    ma = px.rolling(200).mean()
    cand = {
        "매수보유": pd.Series(1.0, index=px.index),
        "200일선": (px > ma).astype(float),
        "변동성타겟 12%": (0.12 / rv).clip(0, 1.5),
        "200일선+변동성타겟": ((px > ma).astype(float) * (0.12 / rv)).clip(0, 1.5),
    }
    rows2 = []
    for nm, w in cand.items():
        s = apply_weights(px, w).dropna()
        yr = s.groupby(s.index.year).apply(lambda t_: (1 + t_).prod() - 1)
        yv = s.groupby(s.index.year).apply(lambda t_: t_.std() * math.sqrt(252))
        rows2.append(dict(전략=nm,
                          연수익_평균=yr.mean(), 연수익_표준편차=yr.std(),
                          연수익_최악=yr.min(), 연수익_최고=yr.max(),
                          연변동성_평균=yv.mean(), 연변동성_표준편차=yv.std()))
    t2 = pd.DataFrame(rows2)
    v = t2.copy()
    for c in v.columns[1:]:
        v[c] = t2[c].map(lambda z: f"{z*100:.1f}%")
    print(v.to_string(index=False))
    print()
    print("  **연수익의 표준편차와 연변동성의 표준편차를 비교하라.**")
    print("  수익률은 해마다 크게 흔들리고, 변동성은 목표 근처에 머문다.")
    print("  그래서 '연 X% 수익'은 약속할 수 없고 '연 Y% 변동성'은 지킬 수 있다.")

    # ── 연도별 ───────────────────────────────────────────────────────
    print()
    print("=" * 120)
    print("■ 3. 연도별 — 어떤 해에 벌고 어떤 해에 잃는가")
    print("=" * 120)
    yy = {}
    for nm, w in cand.items():
        s = apply_weights(px, w).dropna()
        yy[nm] = s.groupby(s.index.year).apply(lambda t_: (1 + t_).prod() - 1)
    ty = pd.DataFrame(yy)
    print(ty.map(lambda z: f"{z*100:+.1f}%").to_string())

    t.to_csv(os.path.join(RESULTS, "tactical.csv"), index=False, encoding="utf-8-sig")
    t2.to_csv(os.path.join(RESULTS, "tactical_target.csv"), index=False,
              encoding="utf-8-sig")
    ty.to_csv(os.path.join(RESULTS, "tactical_yearly.csv"), encoding="utf-8-sig")
    print()
    print("  저장: results/tactical*.csv")


if __name__ == "__main__":
    main()
