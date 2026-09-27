# -*- coding: utf-8 -*-
"""휴장 프리미엄 — 좋은 것을 고르는 대신 나쁜 것을 걸러낸다.

왜 이 각도인가
  §run_closure_ceiling 에서 선별의 구조가 드러났다.
    무작위 10종목   -0.2158%
    후보 전체 균등  -0.2673%
    RVOL 상위10     +0.3418%   <- RVOL 이 +0.56%p 를 혼자 만든다
    완전예지 상위10 +8.6236%   <- 여유가 +8.28%p 남아 있다

  그리고 관심도 계열(공시 rho 0.0043, 뉴스 0.0110)은 그 여유를 못 잡는다.
  RVOL 자신이 0.0576 인데 그 1/5~1/13 이다.

  그런데 선택분의 분포를 보면 다른 길이 보인다.
    평균 +0.342%  **중앙 -0.212%**  양수 45.6%
    하위 10% 제외 시 **+0.913%**
  절반 이상이 지는데 소수의 큰 이익이 평균을 끌어올리는 구조다. 그렇다면
  '더 좋은 것을 고르기'보다 **'큰 손실을 피하기'** 가 지렛대가 클 수 있다.

**이 절은 과적합 위험이 가장 큰 검정이다.**
  선택분이 6,370건뿐인데 필터 후보는 많다. 사후에 잘 듣는 조건을 고르면
  반드시 무언가 나온다. 그래서 세 겹으로 막는다.
    1. 전진검증 — 과거로만 문턱을 정하고 다음 해에 적용
    2. 다중검정 문턱 — N개를 재면 sqrt(2·ln N)
    3. 하위 10% 제외의 사후값(+0.913%)을 **상한**으로 못 박는다.
       어떤 실현 가능한 필터도 이걸 넘을 수 없다. 넘으면 계산이 틀린 것이다.
"""
import os, sys, math
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from run_friday import tstat
from run_closure_ceiling import base_panel

SLOTS = 10
TRAIN_YEARS = 4          # 전진검증 최초 학습 구간


def picks():
    x = base_panel()
    y = x[x["rk_rvol"] <= SLOTS].copy()
    y["date"] = pd.to_datetime(y["date"])
    y["year"] = y["date"].dt.year
    # 15:20 에 알 수 있는 변수만
    y["가격"] = y["close"]
    y["유동성"] = np.log(y["val_ma"].replace(0, np.nan))
    y["당일등락"] = y["ret"]
    y["변동성"] = y["vol20"]
    y["추세4일"] = y["trend4"]
    y["외국인"] = y["frgn"]
    y["RVOL"] = y["rvol"]
    y["휴장일수"] = y["mkt_days"]
    return y


# 휴장일수는 이산값(대부분 3)이라 당일 단면 백분위가 전부 중간에 몰린다.
# 분위 필터의 대상이 아니므로 뺀다 — 넣으면 n=0 인 빈 칸만 나온다.
VARS = ["당일등락", "변동성", "RVOL", "가격", "유동성", "추세4일", "외국인"]


def decile_table(y):
    rows = []
    for v in VARS:
        d = y.dropna(subset=[v])
        if len(d) < 1000:
            continue
        q = d.groupby("date")[v].rank(pct=True)
        for lab, m in (("하위20%", q <= 0.2), ("중간", (q > 0.2) & (q < 0.8)),
                       ("상위20%", q >= 0.8)):
            g = d[m]
            s = g.groupby("date")["net"].mean()
            rows.append(dict(변수=v, 구간=lab, n=len(g), 회당=s.mean(),
                             t값=tstat(s), 중앙=g["net"].median(),
                             큰손실=(g["net"] <= -0.05).mean()))
    return pd.DataFrame(rows)


def apply_filter(y, v, lo=None, hi=None, min_days=100):
    """분위 문턱 밖을 제외. lo/hi 는 당일 단면 백분위.

    min_days 를 인자로 뺀 이유 — 전진검증의 적용 구간은 1년(약 55매매일)이라
    100일을 요구하면 **전부 걸러져 검증이 아예 안 돈다.** 실제로 그랬다.
    """
    d = y.dropna(subset=[v]).copy()
    q = d.groupby("date")[v].rank(pct=True)
    keep = pd.Series(True, index=d.index)
    if lo is not None:
        keep &= q >= lo
    if hi is not None:
        keep &= q <= hi
    z = d[keep]
    if z["date"].nunique() < min_days:
        return None
    return z.groupby("date")["net"].mean()


def summ(s, label, extra=None):
    if s is None or len(s) < 100:
        return None
    yrs = (s.index.max() - s.index.min()).days / 365.25
    eq = (1 + s).cumprod()
    out = dict(전략=label, 매매=len(s), 회당=s.mean(), t값=tstat(s),
               승률=(s > 0).mean(), 연환산=eq.iloc[-1] ** (1 / yrs) - 1,
               MDD=(eq / eq.cummax() - 1).min())
    if extra:
        out.update(extra)
    return out


def show(t):
    v = t.copy()
    for c in ("회당", "중앙"):
        if c in v:
            v[c] = t[c].map(lambda z: f"{z*100:+.3f}%")
    for c in ("승률", "연환산", "MDD", "큰손실", "제외비율"):
        if c in v:
            v[c] = t[c].map(lambda z: f"{z*100:.1f}%")
    for c in ("t값",):
        if c in v:
            v[c] = t[c].map(lambda z: f"{z:+.2f}")
    print(v.to_string(index=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 205, "display.unicode.east_asian_width", True)
    y = picks()
    base = y.groupby("date")["net"].mean()
    ceil_ = y[y["net"] > y["net"].quantile(0.10)].groupby("date")["net"].mean()
    print("=" * 100)
    print("■ 나쁜 것을 걸러낼 수 있는가")
    print("=" * 100)
    print(f"  RVOL 상위{SLOTS} 선택분 {len(y):,}건 / {y['date'].nunique()}매매일 "
          f"/ {y['date'].min().date()}~{y['date'].max().date()}")
    print(f"  현재          회당 {base.mean()*100:+.4f}%  (t={tstat(base):+.2f}, "
          f"중앙 {y['net'].median()*100:+.3f}%, 양수 {(y['net']>0).mean():.1%})")
    print(f"  **상한**      하위10% 사후 제외 시 {ceil_.mean()*100:+.4f}%  "
          f"— 실현 가능한 어떤 필터도 이걸 못 넘는다")
    print(f"  큰 손실(-5% 이하) 비중 {(y['net']<=-0.05).mean():.1%}")

    print()
    print("=" * 100)
    print("[1] 손실이 어디에 몰려 있는가 (15:20 에 알 수 있는 변수만)")
    print("=" * 100)
    t1 = decile_table(y).sort_values("회당")
    show(t1)
    print("  '큰손실' = 그 구간에서 -5% 이하가 나온 비율")

    print()
    print("=" * 100)
    print("[2] 단일 제외 필터 — 전체기간 (과적합 위험. 다음 절에서 전진검증한다)")
    print("=" * 100)
    rows = []
    grid = []
    for v in VARS:
        for lo, hi, lab in ((0.1, None, "하위10% 제외"), (0.2, None, "하위20% 제외"),
                            (None, 0.9, "상위10% 제외"), (None, 0.8, "상위20% 제외")):
            s = apply_filter(y, v, lo, hi)
            if s is None:
                continue
            r = summ(s, f"{v} {lab}")
            if not r:
                continue
            d = y.dropna(subset=[v])
            q = d.groupby("date")[v].rank(pct=True)
            keep = (q >= lo if lo else True) & (q <= hi if hi else True)
            r["제외비율"] = 1 - float(np.mean(keep))
            # **물어야 할 것은 '0보다 큰가'가 아니라 '무필터보다 나은가'다.**
            # 같은 날끼리 짝지어 차이를 검정한다. 필터를 끼워도 기저 전략이
            # 그대로 살아 있으므로, 수준의 t값은 필터와 거의 무관하게 높다.
            b0 = d.groupby("date")["net"].mean()
            diff = (s - b0).dropna()
            r["개선"] = float(diff.mean())
            r["개선t"] = float(tstat(diff))
            r["변수"], r["lo"], r["hi"] = v, lo, hi
            rows.append(r)
            grid.append((v, lo, hi))
    t2 = pd.DataFrame(rows).sort_values("개선", ascending=False)
    thr = math.sqrt(2 * math.log(max(len(t2), 2)))
    v2 = t2.head(10).drop(columns=["변수", "lo", "hi", "MDD", "연환산"]).copy()
    v2["개선"] = t2.head(10)["개선"].map(lambda z: f"{z*100:+.4f}%p")
    v2["개선t"] = t2.head(10)["개선t"].map(lambda z: f"{z:+.2f}")
    show(v2)
    print(f"  ... 총 {len(t2)}종. 개선이 양수인 것 {int((t2['개선'] > 0).sum())}종")
    print(f"  **개선폭의 다중검정 문턱 t >= {thr:.2f} — 넘는 것 "
          f"{int((t2['개선t'] >= thr).sum())}종**")
    print("  (수준의 t값이 아니라 **무필터 대비 개선폭**의 t값이다. 필터를 끼워도")
    print("   기저 전략이 남아 있어 수준의 t는 필터와 거의 무관하게 높게 나온다.)")

    print()
    print("=" * 100)
    print("[3] 전진검증 — 과거 4년으로 최고 필터를 고르고 **다음 해**에 적용")
    print("=" * 100)
    years = sorted(y["year"].unique())
    oos, chosen = [], []
    for yr in years:
        tr = y[y["year"] < yr]
        te = y[y["year"] == yr]
        if tr["year"].nunique() < TRAIN_YEARS or not len(te):
            continue
        best, bv = None, -9
        for v, lo, hi in grid:
            s = apply_filter(tr, v, lo, hi, min_days=60)
            if s is None or len(s) < 50:
                continue
            if s.mean() > bv:
                bv, best = s.mean(), (v, lo, hi)
        if best is None:
            continue
        s_te = apply_filter(te, *best, min_days=20)
        if s_te is None or not len(s_te):
            continue
        base_te = te.groupby("date")["net"].mean()
        oos.append(s_te)
        chosen.append(dict(연도=yr, 선택필터=f"{best[0]} {best[1]}~{best[2]}",
                           학습회당=bv, 적용회당=s_te.mean(),
                           무필터=base_te.mean(),
                           개선=s_te.mean() - base_te.mean()))
    if chosen:
        t3 = pd.DataFrame(chosen)
        v3 = t3.copy()
        for c in ("학습회당", "적용회당", "무필터", "개선"):
            v3[c] = t3[c].map(lambda z: f"{z*100:+.3f}%")
        print(v3.to_string(index=False))
        allo = pd.concat(oos).sort_index()
        yrs_o = (allo.index.max() - allo.index.min()).days / 365.25
        bo = y[y["year"] >= t3["연도"].min()].groupby("date")["net"].mean()
        print()
        print(f"  표본외 전체: 필터 {allo.mean()*100:+.4f}% (t={tstat(allo):+.2f}) "
              f"vs 무필터 {bo.mean()*100:+.4f}% (t={tstat(bo):+.2f})")
        print(f"  개선 {(allo.mean()-bo.mean())*100:+.4f}%p  "
              f"/ 연도별 개선 양수 {int((t3['개선']>0).sum())}/{len(t3)}년")
        print(f"  ** 전진검증에서 개선이 안 나오면 [2]의 결과는 과적합이다. **")
    else:
        print("  학습 구간 부족")
        t3 = pd.DataFrame()

    for nm, t in (("closure_filter_decile", t1), ("closure_filter_grid", t2),
                  ("closure_filter_wf", t3)):
        if len(t):
            t.to_csv(os.path.join(RESULTS, f"{nm}.csv"), index=False,
                     encoding="utf-8-sig")
    print()
    print("  저장: results/closure_filter_*.csv")


if __name__ == "__main__":
    main()
