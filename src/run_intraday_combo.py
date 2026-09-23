# -*- coding: utf-8 -*-
"""복합 신호 — 묶으면 달라지는가.

단일 신호는 전멸했다(run_intraday_signal). 32개 분위가 전부 음수였고,
'장중 상승세가 강할수록 이후가 나쁘다'는 방향까지 일관됐다. 그렇다고
복합 신호가 실패한 것은 아니다. 두 신호의 **교차**가 각각의 단독과 다른
정보를 담는 경우가 있다 — 거래량은 터졌는데 가격은 안 움직인 종목(매집)
같은 것이 그 예다.

여기서 세 가지를 한다.
  1. 격자 — 첫시간 수익률 x 첫시간 RVOL 5x5. 교차가 있으면 여기서 보인다.
  2. 전진 복합 — 16개 신호를 회귀로 묶되 **과거로만 적합**하고 미래에 적용.
     과거 전체로 적합해 같은 구간을 평가하면 반드시 좋아 보인다.
  3. 손익분기 역산 — 되게 하려면 무엇이 얼마나 필요한가.

전진 설계
  적합창  2023-09 ~ 직전월 (확장창)
  적용    당월. 매월 재적합.
  첫 적용 2024-10 (1년 이상 적합 데이터 확보 후)
신호는 **당일 단면 순위**로 표준화한다. 수준 자체는 시장 국면을 타므로
순위가 안정적이다.
"""
import os, sys, math
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import FEE_BUY, FEE_SELL
from run_friday import tstat
from run_intraday_signal import (build, realized, daily, summ, show,
                                 SIGNALS, LABEL, SLIP, TARGET)

TRAIN_END0 = "2024-10-01"      # 첫 적용 시점
MIN_TRAIN = 50_000             # 적합에 필요한 최소 표본. 제한 패널에서는 낮춘다.
COST = None                    # realized() 안에서 연도별로 처리


def ranks(x, cols):
    """당일 단면 순위 -> [-0.5, +0.5]. 결측은 0(중립)."""
    out = {}
    for c in cols:
        r = x.groupby("date")[c].rank(pct=True) - 0.5
        out[c] = r.fillna(0.0)
    return pd.DataFrame(out, index=x.index)


def ols_fit(X, y):
    A = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    return b


def logit_fit(X, y, iters=25, ridge=1e-4):
    """뉴턴법 로지스틱. P(+3% 도달)을 직접 적합한다."""
    A = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        z = np.clip(A @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        s = p * (1 - p) + 1e-9
        H = A.T @ (A * s[:, None]) + ridge * np.eye(A.shape[1])
        gr = A.T @ (y - p) - ridge * w
        step = np.linalg.solve(H, gr)
        w += step
        if np.abs(step).max() < 1e-7:
            break
    return w


def walkforward(x, target=TARGET, start=None):
    """매월 재적합 -> 당월 예측. 세 가지 목적함수를 비교한다."""
    net, hit = realized(x, target)
    x = x.assign(_net=net.values, _hit=hit.astype(float))
    R = ranks(x, SIGNALS)
    x = x.assign(**{f"r_{c}": R[c].values for c in SIGNALS})
    rc = [f"r_{c}" for c in SIGNALS]

    months = sorted(x["date"].dt.to_period("M").unique())
    start = pd.Period(start or TRAIN_END0, "M")
    preds = []
    for m in months:
        if m < start:
            continue
        tr = x[x["date"].dt.to_period("M") < m]
        te = x[x["date"].dt.to_period("M") == m]
        if len(tr) < MIN_TRAIN or not len(te):
            continue
        Xtr, Xte = tr[rc].values, te[rc].values
        row = dict(code=te["code"].values, date=te["date"].values,
                   net=te["_net"].values, hit=te["_hit"].values,
                   fwd=te["fwd"].values)
        b = ols_fit(Xtr, tr["_net"].values)
        row["s_net"] = np.column_stack([np.ones(len(Xte)), Xte]) @ b
        b = ols_fit(Xtr, tr["fwd"].values)
        row["s_fwd"] = np.column_stack([np.ones(len(Xte)), Xte]) @ b
        w = logit_fit(Xtr, tr["_hit"].values)
        row["s_hit"] = np.column_stack([np.ones(len(Xte)), Xte]) @ w
        preds.append(pd.DataFrame(row))
    return pd.concat(preds, ignore_index=True) if preds else None


def topn(p, score, n, asc=False):
    y = p.sort_values(["date", score], ascending=[True, asc]).groupby("date").head(n)
    return y.groupby("date")["net"].mean(), y


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 215, "display.unicode.east_asian_width", True)
    x = build()
    net, hit = realized(x)
    base_d = daily(net, x["date"])
    yrs = (x["date"].max() - x["date"].min()).days / 365.25

    print("=" * 108)
    print("■ 복합 신호 검정 — 장중 상승 신호로 당일 +3%")
    print("=" * 108)
    print(f"  패널 {len(x):,}건 / {x['code'].nunique():,}종목 / "
          f"{x['date'].min().date()}~{x['date'].max().date()} ({yrs:.1f}년, "
          f"{x['date'].nunique()}거래일, 일평균 {len(x)/x['date'].nunique():.0f}종목)")
    print(f"  관측 09:00~10:00 -> 진입 10:00 시가 -> 청산 종가 (목표 {TARGET*100:.0f}% 도달 시 익절)")
    print(f"  비용 왕복 마찰 {2*SLIP*100:.2f}% + 수수료 {(FEE_BUY+FEE_SELL)*100:.3f}% "
          f"+ 세금 {x['tax'].mean()*100:.3f}% = {(2*SLIP+FEE_BUY+FEE_SELL+x['tax'].mean())*100:.3f}%p")
    print(f"  기저선 10:00->종가 {x['fwd'].mean()*100:+.4f}% / "
          f"+3% 도달률 {hit.mean():.2%} / 목표전략 순수익 {base_d.mean()*100:+.4f}%")

    # ── 1. 격자 ──────────────────────────────────────────────────────
    print()
    print("=" * 108)
    print("■ 1. 격자 — 첫시간 수익률 × 첫시간 RVOL (교차가 있으면 여기서 보인다)")
    print("=" * 108)
    v = x.dropna(subset=["h1", "h1_rvol"]).copy()
    v["qr"] = v.groupby("date")["h1"].transform(
        lambda s: pd.qcut(s, 5, labels=False, duplicates="drop"))
    v["qv"] = v.groupby("date")["h1_rvol"].transform(
        lambda s: pd.qcut(s, 5, labels=False, duplicates="drop"))
    nv, hv = realized(v)
    v = v.assign(_n=nv.values, _h=hv.astype(float))
    for lab, col, fmt in (("순수익(비용후, 일별)", "_n", lambda z: f"{z*100:+.3f}%"),
                          ("+3% 도달률", "_h", lambda z: f"{z*100:.1f}%")):
        g = v.groupby(["qr", "qv", "date"])[col].mean().groupby(level=[0, 1]).mean() \
            if col == "_n" else v.groupby(["qr", "qv"])[col].mean()
        t = g.unstack()
        t.index = [f"수익률 {i+1}분위" for i in t.index]
        t.columns = [f"RVOL{i+1}" for i in t.columns]
        print(f"\n  [{lab}]  행=첫시간 수익률(1 낮음 → 5 높음), 열=첫시간 RVOL")
        print(t.map(fmt).to_string())
    best = v.groupby(["qr", "qv", "date"])["_n"].mean().groupby(level=[0, 1]).mean()
    bi = best.idxmax()
    bs = v[(v["qr"] == bi[0]) & (v["qv"] == bi[1])].groupby("date")["_n"].mean()
    print(f"\n  최고 칸 수익률{bi[0]+1}분위 × RVOL{bi[1]+1}: "
          f"{bs.mean()*100:+.4f}% (t={tstat(bs):+.2f}, {len(bs)}일)")
    print(f"  25칸 중 양수 {int((best>0).sum())}칸. 25칸을 뒤져 고른 최고값이므로 "
          f"다중검정 문턱은 t>={math.sqrt(2*math.log(25)):.2f}")

    # ── 2. 전진 복합 ─────────────────────────────────────────────────
    print()
    print("=" * 108)
    print("■ 2. 전진 복합 — 16개 신호 회귀, 과거로만 적합해 미래에 적용")
    print("=" * 108)
    p = walkforward(x)
    if p is None:
        print("  적합 표본 부족")
        return
    p["date"] = pd.to_datetime(p["date"])
    print(f"  검증구간 {p['date'].min().date()} ~ {p['date'].max().date()} "
          f"({p['date'].nunique()}거래일, {len(p):,}건) — 전부 표본 외")
    rows = []
    for sc, nm in (("s_net", "목표전략 순수익 적합"), ("s_fwd", "종가수익률 적합"),
                   ("s_hit", "+3% 도달확률 적합")):
        for n in (3, 5, 10, 20):
            s, y = topn(p, sc, n)
            r = summ(s, f"{nm} 상위{n}", dict(도달률=y["hit"].mean()))
            if r:
                rows.append(r)
    # 반대 방향 (하위 = 장중 약세 매수)
    for n in (3, 10):
        s, y = topn(p, "s_net", n, asc=True)
        r = summ(s, f"목표전략 적합 **하위**{n}", dict(도달률=y["hit"].mean()))
        if r:
            rows.append(r)
    s = p.groupby("date")["net"].mean()
    r = summ(s, "선별 없음 (전체 평균)", dict(도달률=p["hit"].mean()))
    if r:
        rows.append(r)
    t2 = pd.DataFrame(rows).sort_values("회당", ascending=False)
    show(t2)
    thr = math.sqrt(2 * math.log(max(len(t2), 2)))
    print(f"  다중검정 문턱 t >= {thr:.2f} ({len(t2)}종 검정). "
          f"넘는 것 {int((t2['t값']>=thr).sum())}종")

    # ── 3. 목표 수준별 ───────────────────────────────────────────────
    print()
    print("=" * 108)
    print("■ 3. 목표 수준을 낮추면 되는가 (전진 복합 상위10 고정)")
    print("=" * 108)
    rows = []
    for tg in (0.01, 0.02, 0.03, 0.05, 0.10):
        pt = walkforward(x, tg)
        s, y = topn(pt, "s_net", 10)
        r = summ(s, f"목표 {tg*100:.0f}%", dict(도달률=y["hit"].mean()))
        if r:
            rows.append(r)
    t3 = pd.DataFrame(rows)
    show(t3)

    # ── 4. 손익분기 역산 ─────────────────────────────────────────────
    print()
    print("=" * 108)
    print("■ 4. 손익분기 — 되게 하려면 무엇이 얼마나 필요한가")
    print("=" * 108)
    c = 2 * SLIP + FEE_BUY + FEE_SELL + x["tax"].mean()
    best_row = t2.iloc[0]
    print(f"  (a) 비용을 0으로 만들어도: 최고 전략 {best_row['회당']*100:+.4f}% "
          f"+ {c*100:.3f}%p = {(best_row['회당']+c)*100:+.4f}%")
    print(f"      → 비용 전 총수익부터 {'양수다' if best_row['회당']+c>0 else '음수다'}. "
          f"{'비용이 문제가 아니다.' if best_row['회당']+c<=0 else ''}")
    need = -x["fwd"].mean() + c
    print(f"  (b) 회당 +3%를 '평균'으로 내려면 필요한 초과수익: "
          f"{(TARGET+c)*100:.3f}%p (기저선 {x['fwd'].mean()*100:+.4f}% 기준 "
          f"{(TARGET+c-x['fwd'].mean())*100:.3f}%p)")
    p10 = x["fwd"].quantile(0.99)
    print(f"      비교: 전체 종목일 중 상위 1%의 10:00→종가가 {p10*100:+.2f}%다. "
          f"매일 상위 1%를 맞혀야 한다는 뜻이다.")
    print(f"  (c) 도달률을 올리면 되는가 — **여기가 이 연구의 급소다.**")
    pd_all = x.loc[x["up"] < TARGET, "fwd"].mean()
    br_all = (c - pd_all) / (TARGET - pd_all)
    print(f"      무조건부로 계산하면: 미달 시 평균 {pd_all*100:+.3f}% "
          f"-> 손익분기 도달률 {br_all:.1%}")
    print(f"      도달확률 적합 상위3의 실제 도달률은 {t2['도달률'].max():.1%}. "
          f"문턱을 한참 넘는데도 회당 {t2.sort_values('도달률').iloc[-1]['회당']*100:+.3f}%다.")
    print(f"      **미달 시 평균이 집단마다 다르기 때문이다.** 도달률로 고르면")
    print(f"      변동성이 큰 종목이 뽑히고, 막힌 upside(+3% 고정)보다 "
          f"열린 downside가 더 빨리 자란다.")
    print()
    print("      [전략별 분해]  회당 = 도달률x3% + (1-도달률)x미달시평균 - 비용")
    rows = []
    for sc, nm in (("s_hit", "도달확률 적합"), ("s_net", "목표전략 적합")):
        for n in (3, 10, 20):
            _, y = topn(p, sc, n)
            miss = y[y["hit"] == 0]
            hr = y["hit"].mean()
            mm = miss["fwd"].mean()
            rows.append(dict(전략=f"{nm} 상위{n}", 도달률=hr, 미달시평균=mm,
                             손익분기도달률=(c - mm) / (TARGET - mm),
                             총수익=hr * TARGET + (1 - hr) * mm,
                             순수익=hr * TARGET + (1 - hr) * mm - c))
    _, yall = topn(p, "s_net", 10_000)
    hr = yall["hit"].mean(); mm = yall[yall["hit"] == 0]["fwd"].mean()
    rows.append(dict(전략="선별 없음", 도달률=hr, 미달시평균=mm,
                     손익분기도달률=(c - mm) / (TARGET - mm),
                     총수익=hr * TARGET + (1 - hr) * mm,
                     순수익=hr * TARGET + (1 - hr) * mm - c))
    t4 = pd.DataFrame(rows).sort_values("도달률", ascending=False)
    v4 = t4.copy()
    for cc in ("도달률", "손익분기도달률"):
        v4[cc] = t4[cc].map(lambda z: f"{z*100:.1f}%")
    for cc in ("미달시평균", "총수익", "순수익"):
        v4[cc] = t4[cc].map(lambda z: f"{z*100:+.3f}%")
    v4["여유"] = (t4["도달률"] - t4["손익분기도달률"]).map(lambda z: f"{z*100:+.1f}%p")
    print(v4.to_string(index=False))
    print("      도달률이 오를수록 손익분기 도달률이 **같이** 오른다. 따라잡지 못한다.")

    for nm, t in (("intraday_combo_wf", t2), ("intraday_combo_target", t3)):
        t.to_csv(os.path.join(RESULTS, f"{nm}.csv"), index=False, encoding="utf-8-sig")
    print()
    print("  저장: results/intraday_combo_*.csv")


if __name__ == "__main__":
    main()
