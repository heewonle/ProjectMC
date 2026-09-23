# -*- coding: utf-8 -*-
"""휴장 프리미엄 + 지수 — 놀고 있는 77%를 어떻게 할 것인가.

여기까지의 정리
  · 팩터 12종: 전부 지수 보유(KOSPI 연 11.6%, 샤프 0.51)에 졌다
  · 추세추종·변동성타겟: 한국에서는 수익을 깎는다 (200일선 연 6.5%)
  · 휴장 프리미엄: 연 21.9%, MDD -22.0%, **그런데 노출이 23%뿐이다**

마지막 것이 이 절의 출발점이다. 휴장 프리미엄은 1년에 55일만 시장에 있고
**나머지 77%의 시간은 현금으로 논다.** 그 자본을 지수에 넣으면 어떻게 되는가.

조합 방식
  A. 휴장일에는 휴장 프리미엄, 나머지 날은 KOSPI
  B. 휴장일에는 휴장 프리미엄, 나머지 날은 현금 (현재 설계)
  C. KOSPI 매수보유
  D. 휴장 프리미엄 + 지수를 **동시에** (자본 2배 필요 — 참고용)

주의
  · 조합 A 는 휴장 매매 전날 지수를 팔고 다음날 다시 사야 한다. 그 비용을
    실제로 매긴다. 연 55회 왕복이면 무시할 수 없다.
  · 휴장 프리미엄 수익률은 **매매일 하루치**다. 지수 수익률과 시간 단위를
    맞춰야 한다 — 매매일에는 휴장 프리미엄, 나머지 거래일에는 지수.
  · 지수는 배당 제외 가격지수다(총수익은 연 2%p 가량 높다).
"""
import os, sys, math
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from run_friday import tstat
from benchmarks import index_series
from run_combine import panel as cpanel, net as cnet

ETF_COST = 0.0005 + 0.00015      # 편도. 국내 주식형 ETF 는 증권거래세 없음
START = "2015-01-01"


def closure_series(n=10):
    """휴장 프리미엄 매매일별 순수익 (RVOL 상위 n, 균등)."""
    c = cpanel()
    x = c[c["mkt_days"] >= 2].copy()
    rk = x.groupby("date")["rvol"].rank(ascending=False, method="first")
    x = x[rk <= n]
    return x.assign(net=cnet(x)).groupby("date")["net"].mean()


def stats(s, label, extra=None):
    s = s.dropna()
    if len(s) < 250:
        return None
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    eq = (1 + s).cumprod()
    ann = eq.iloc[-1] ** (1 / yrs) - 1
    vol = s.std() * math.sqrt(252)
    yr = s.groupby(s.index.year).apply(lambda t: (1 + t).prod() - 1)
    out = dict(전략=label, 연환산=ann, 연변동성=vol,
               샤프=ann / vol if vol else np.nan,
               MDD=(eq / eq.cummax() - 1).min(),
               최악연=yr.min(), 양수연=(yr > 0).mean(),
               자산10만=100_000 * eq.iloc[-1])
    if extra:
        out.update(extra)
    return out


def show(t):
    v = t.copy()
    for c in ("연환산", "연변동성", "MDD", "최악연", "양수연", "시장노출"):
        if c in v:
            v[c] = t[c].map(lambda z: f"{z*100:.1f}%")
    v["샤프"] = t["샤프"].map(lambda z: f"{z:+.2f}")
    v["자산10만"] = t["자산10만"].map(lambda z: f"{z:,.0f}")
    print(v.to_string(index=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 215, "display.unicode.east_asian_width", True)

    cl = closure_series(10)
    ks = index_series("KOSPI", start=START.replace("-", "")).astype(float)
    ks = ks[ks.index >= START]
    idx_r = ks.pct_change().fillna(0.0)

    # 공통 구간
    lo = max(cl.index.min(), idx_r.index.min())
    hi = min(cl.index.max(), idx_r.index.max())
    idx_r = idx_r[(idx_r.index >= lo) & (idx_r.index <= hi)]
    cl = cl[(cl.index >= lo) & (cl.index <= hi)]
    days = idx_r.index
    is_cl = pd.Series(days.isin(cl.index), index=days)

    print(f"■ 휴장 프리미엄 + 지수 조합  {lo.date()} ~ {hi.date()} "
          f"({(hi-lo).days/365.25:.1f}년)")
    print(f"  거래일 {len(days):,}일 중 휴장 매매일 {int(is_cl.sum())}일 "
          f"({is_cl.mean():.1%}) — 나머지 {1-is_cl.mean():.1%} 가 놀고 있다")
    print(f"  ETF 편도 비용 {ETF_COST*100:.3f}%")

    rows = []

    # C. 지수 매수보유
    rows.append(stats(idx_r - 0.0, "C. KOSPI 매수보유", dict(시장노출=1.0)))

    # B. 휴장 프리미엄만 (나머지 현금)
    b = pd.Series(0.0, index=days)
    b.loc[cl.index] = cl.values
    rows.append(stats(b, "B. 휴장 프리미엄만 (나머지 현금)",
                      dict(시장노출=float(is_cl.mean()))))

    # A. 휴장일엔 휴장 프리미엄, 나머지 날엔 지수
    #    휴장 매매일 전날 지수를 팔고, 재개일에 다시 산다 -> 왕복 비용
    a = idx_r.copy()
    a.loc[cl.index] = cl.values
    switch = is_cl.astype(int).diff().abs().fillna(0)     # 들어가고 나온 횟수
    a = a - switch * ETF_COST
    rows.append(stats(a, "A. 휴장일=프리미엄 / 그 외=KOSPI", dict(시장노출=1.0)))

    # D. 동시 보유 (자본 2배) — 참고용
    d = idx_r.copy()
    d.loc[cl.index] = idx_r.loc[cl.index].values + cl.values
    rows.append(stats(d, "D. 지수 + 프리미엄 동시 (자본 2배 필요)",
                      dict(시장노출=2.0)))

    t = pd.DataFrame([r for r in rows if r]).sort_values("샤프", ascending=False)
    print()
    print("=" * 118)
    print("■ 1. 조합 성과")
    print("=" * 118)
    show(t)

    # ── 전환 비용 민감도 ─────────────────────────────────────────────
    print()
    print("=" * 118)
    print("■ 2. 조합 A 의 전환 비용 민감도 — 연 55회 드나드는 값이 얼마나 비싼가")
    print("=" * 118)
    rows2 = []
    for c_ in (0.0, 0.00065, 0.0010, 0.0020, 0.0030):
        a2 = idx_r.copy()
        a2.loc[cl.index] = cl.values
        a2 = a2 - switch * c_
        r = stats(a2, f"편도 {c_*100:.3f}%")
        if r:
            rows2.append(r)
    t2 = pd.DataFrame(rows2)
    show(t2.drop(columns=["자산10만"]).assign(자산10만=t2["자산10만"]))
    n_sw = int(switch.sum())
    print(f"  전환 {n_sw}회 / {(hi-lo).days/365.25:.1f}년 = 연 {n_sw/((hi-lo).days/365.25):.0f}회")

    # ── 연도별 ───────────────────────────────────────────────────────
    print()
    print("=" * 118)
    print("■ 3. 연도별")
    print("=" * 118)
    yy = pd.DataFrame({
        "C.지수": idx_r.groupby(idx_r.index.year).apply(lambda s: (1 + s).prod() - 1),
        "B.프리미엄만": b.groupby(b.index.year).apply(lambda s: (1 + s).prod() - 1),
        "A.조합": a.groupby(a.index.year).apply(lambda s: (1 + s).prod() - 1),
    })
    print(yy.map(lambda z: f"{z*100:+.1f}%").to_string())
    print()
    print(f"  A가 C를 이긴 해: {int((yy['A.조합'] > yy['C.지수']).sum())}/{len(yy)}")
    print(f"  A가 B를 이긴 해: {int((yy['A.조합'] > yy['B.프리미엄만']).sum())}/{len(yy)}")

    t.to_csv(os.path.join(RESULTS, "portfolio_combo.csv"), index=False,
             encoding="utf-8-sig")
    yy.to_csv(os.path.join(RESULTS, "portfolio_yearly.csv"), encoding="utf-8-sig")
    print()
    print("  저장: results/portfolio_*.csv")


if __name__ == "__main__":
    main()
