# -*- coding: utf-8 -*-
"""조합 선별의 전진분석 — 개선인가 과적합인가.

run_combine.py 에서 선별 변수 9가지를 같은 데이터로 비교했고,
'RVOL 상위100 ∩ 당일등락 상위20' 이 현행(RVOL 상위10)보다 좋게 나왔다.
  현행   : 회당 +0.3429%, t=5.93, 연 +19.9%
  교차   : 회당 +0.4672%, t=7.05, 연 +28.1%

그러나 이것은 **같은 표본에서 9개를 비교해 고른 것**이다. 다중검정이다.
9개 중 가장 좋은 것은 우연으로도 좋아 보인다. 표본외로 확인해야 한다.

두 가지로 검증한다
  W1 전진분석 — 과거 구간에서 선별 변수를 고르고, 다음 구간에서 그대로 쓴다.
     선택 자체를 표본내에 두고 성과만 표본외로 잰다.
  W2 단순 분할 — 전반기에서 고른 것을 후반기에 적용.

ProjectMC 의 기존 전진분석(run_walkforward.py)과 같은 원칙이다.
"고정 파라미터가 아니라 '고르는 행위'까지 표본외로 밀어낸다."
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import FEE_BUY, FEE_SELL
from run_friday import tstat
from run_combine import panel, net

# 후보 선별 규칙 — (이름, 적용 함수)
def _rank(x, col, asc=False):
    return x.groupby("date")[col].rank(ascending=asc, method="first")


def sel_rvol(x, n=10):
    return x[_rank(x, "rvol") <= n]


def sel_ret(x, n=10):
    return x[_rank(x, "ret") <= n]


def sel_cross(x, rv=100, rt=20, n=10):
    y = x[(_rank(x, "rvol") <= rv) & (_rank(x, "ret") <= rt)]
    return y[_rank(y, "rvol") <= n]


def sel_cross2(x, rv=20, rt=50, n=10):
    y = x[(_rank(x, "rvol") <= rv) & (_rank(x, "ret") <= rt)]
    return y[_rank(y, "rvol") <= n]


CANDIDATES = [
    ("RVOL 상위10 (현행)", sel_rvol),
    ("당일등락 상위10", sel_ret),
    ("RVOL100 ∩ 등락20", sel_cross),
    ("RVOL20 ∩ 등락50", sel_cross2),
]


def perf(x):
    if not len(x) or x["date"].nunique() < 5:
        return None, None
    s = x.assign(net=net(x)).groupby("date")["net"].mean()
    return s.mean(), s


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 230, "display.unicode.east_asian_width", True)
    c = panel()
    sig = c[c["mkt_days"] >= 2].copy()
    years = sorted(sig["date"].dt.year.unique())
    print(f"휴장일 후보 {len(sig):,}건 / {sig['date'].nunique()}매매일 / "
          f"{years[0]}~{years[-1]}")

    # ── W1 전진분석 ──────────────────────────────────────────────────
    print()
    print("=" * 100)
    print("■ W1. 전진분석 — 과거로 고르고 다음 해에 그대로 쓴다")
    print("=" * 100)
    rows = []
    oos = {nm: [] for nm, _ in CANDIDATES}
    picked_oos = []
    for i in range(3, len(years)):
        tr = sig[sig["date"].dt.year < years[i]]
        te = sig[sig["date"].dt.year == years[i]]
        best, best_m = None, -9
        scores = {}
        for nm, fn in CANDIDATES:
            m, _ = perf(fn(tr))
            scores[nm] = m
            if m is not None and m > best_m:
                best, best_m = nm, m
        fn = dict(CANDIDATES)[best]
        m_te, s_te = perf(fn(te))
        picked_oos.append((years[i], best, m_te, s_te))
        for nm, f2 in CANDIDATES:
            mm, ss = perf(f2(te))
            if ss is not None:
                oos[nm].append(ss)
        rows.append(dict(연도=years[i], 선택=best,
                         표본내=best_m, 표본외=m_te,
                         현행표본외=perf(sel_rvol(te))[0]))
    t1 = pd.DataFrame(rows)
    v = t1.copy()
    for k in ("표본내", "표본외", "현행표본외"):
        v[k] = t1[k].map(lambda x: f"{x*100:+.4f}%" if x is not None else "-")
    print(v.to_string(index=False))
    sel_s = pd.concat([s for _, _, _, s in picked_oos if s is not None])
    cur_s = pd.concat(oos["RVOL 상위10 (현행)"])
    print()
    print(f"  전진분석 선택 규칙 표본외: 회당 {sel_s.mean()*100:+.4f}%  "
          f"t={tstat(sel_s):+.2f}  ({len(sel_s)}회)")
    print(f"  현행(RVOL 상위10) 표본외 : 회당 {cur_s.mean()*100:+.4f}%  "
          f"t={tstat(cur_s):+.2f}  ({len(cur_s)}회)")
    diff = sel_s.align(cur_s, join="inner")
    d = diff[0] - diff[1]
    print(f"  차이: {d.mean()*100:+.4f}%p  t={tstat(d):+.2f}  "
          f"({'개선 유의' if abs(tstat(d)) > 2 else '유의하지 않음'})")

    # ── W2 단순 분할 ─────────────────────────────────────────────────
    print()
    print("=" * 100)
    print("■ W2. 전·후반 분할 — 전반기에서 고른 것을 후반기에")
    print("=" * 100)
    mid = sig["date"].quantile(0.5)
    a, b = sig[sig["date"] <= mid], sig[sig["date"] > mid]
    rows = []
    for nm, fn in CANDIDATES:
        ma, _ = perf(fn(a))
        mb, sb = perf(fn(b))
        rows.append(dict(선별=nm, 전반기=ma, 후반기=mb,
                         후반기t=tstat(sb) if sb is not None else np.nan))
    t2 = pd.DataFrame(rows)
    v = t2.copy()
    for k in ("전반기", "후반기"):
        v[k] = t2[k].map(lambda x: f"{x*100:+.4f}%")
    v["후반기t"] = t2["후반기t"].map(lambda x: f"{x:+.2f}")
    print(v.to_string(index=False))
    win_a = t2.loc[t2["전반기"].idxmax(), "선별"]
    print(f"  전반기 1위: {win_a}")
    print(f"  그 규칙의 후반기 성과: "
          f"{t2.loc[t2['선별'] == win_a, '후반기'].iloc[0]*100:+.4f}% "
          f"(후반기 1위는 {t2.loc[t2['후반기'].idxmax(), '선별']})")

    # ── 연도별 안정성 ────────────────────────────────────────────────
    print()
    print("=" * 100)
    print("■ W3. 연도별 — 교차 조건이 꾸준히 이기는가")
    print("=" * 100)
    rows = []
    for y in years:
        te = sig[sig["date"].dt.year == y]
        r = dict(연도=y)
        for nm, fn in CANDIDATES:
            m, _ = perf(fn(te))
            r[nm] = m
        rows.append(r)
    t3 = pd.DataFrame(rows)
    v = t3.copy()
    for nm, _ in CANDIDATES:
        v[nm] = t3[nm].map(lambda x: f"{x*100:+.3f}%" if pd.notna(x) else "-")
    print(v.to_string(index=False))
    beat = (t3["RVOL100 ∩ 등락20"] > t3["RVOL 상위10 (현행)"]).sum()
    print(f"  교차 조건이 현행을 이긴 해: {beat}/{len(t3)}")

    for nm, t in (("combine_wf", t1), ("combine_split", t2), ("combine_yearly", t3)):
        t.to_csv(os.path.join(RESULTS, f"{nm}.csv"), index=False, encoding="utf-8-sig")
    print()
    print("  저장: results/combine_wf.csv, combine_split.csv, combine_yearly.csv")


if __name__ == "__main__":
    main()
