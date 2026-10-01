# -*- coding: utf-8 -*-
"""얼마나 들고 있어야 지수를 이기나 — 보유기간별 초과수익.

[A] 사건연구: 신호가 뜬 달 말에 사서 h개월(1~36) 보유했을 때 코스피 대비 누적 초과수익.
    월별 코호트 평균을 다시 평균(달마다 같은 무게), t 는 겹침을 고려한 Newey-West(시차 h-1).
    '이길 확률' = 개별 진입 중 h개월 뒤 코스피를 앞선 비율.
[B] 실제 운용(Jegadeesh-Titman 겹침 포트폴리오): 매달 새 코호트를 사서 h개월 보유,
    포트폴리오 = 최근 h개 코호트의 동일가중. 비용 후 연환산, 코스피·유니버스 대비.
    보유를 길게 하면 회전율이 1/h 로 줄어든다 — 비용 절감과 신호 소멸의 균형점을 찾는다.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import mats, entries, SIGNALS, OUT       # noqa: E402
import study                                         # noqa: E402
from engine import TAX, FEE_BUY, FEE_SELL           # noqa: E402

H = [1, 2, 3, 6, 9, 12, 18, 24, 36]
SPLIT = study.SPLIT


def nw_t(x, lag):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return np.nan
    e = x - x.mean()
    v = (e @ e) / n
    for L in range(1, min(lag, n - 1) + 1):
        w = 1 - L / (lag + 1)
        v += 2 * w * (e[L:] @ e[:-L]) / n
    return x.mean() / np.sqrt(v / n)


def cum_tables(m):
    """누적 로그수익 행렬 — 구간 수익을 빼기로 구한다."""
    L = np.log1p(m["MR"].fillna(0)).cumsum()
    LK = np.log1p(m["K"].reindex(L.index).fillna(0)).cumsum()
    return L, LK


def event_study(p, m):
    L, LK = cum_tables(m)
    months = L.index
    pos = {ym: i for i, ym in enumerate(months)}
    rows = []
    # 유니버스 동일가중의 h개월 수익(같은 달 진입 기준) — 소형주 효과를 걷어낸 비교용
    i_all = p["ym"].map(pos).values
    c_all = L.columns.get_indexer(p["code"])
    uni = {}
    for h in H:
        ok = i_all + h < len(months)
        s = np.exp(L.values[i_all[ok] + h, c_all[ok]] - L.values[i_all[ok], c_all[ok]]) - 1
        uni[h] = pd.Series(s).groupby(p["ym"].values[ok]).mean()
    for name, f in SIGNALS.items():
        x = p[f(p).fillna(False).astype(bool)]
        if x.empty:
            continue
        i0 = x["ym"].map(pos).values
        cols = L.columns.get_indexer(x["code"])
        for h in H:
            ok = i0 + h < len(months)
            a, c = i0[ok], cols[ok]
            s = np.exp(L.values[a + h, c] - L.values[a, c]) - 1
            k = np.exp(LK.values[a + h] - LK.values[a]) - 1
            d = pd.DataFrame({"ym": x["ym"].values[ok], "ex": s - k, "s": s})
            coh = d.groupby("ym")["ex"].mean()
            cou = d.groupby("ym")["s"].mean() - uni[h]
            for half, sl in (("전체", slice(None)), ("설계 2017-21", slice(None, SPLIT)),
                             ("검증 2022-26", slice(SPLIT + 1, None))):
                cc = coh.loc[sl]
                dd = d[d["ym"].isin(cc.index)]
                cu = cou.loc[sl].dropna()
                rows.append(dict(신호=name, 구간=half, 보유개월=h, 코호트=len(cc), 진입수=len(dd),
                                 유니버스초과=cu.mean(), 유니버스초과_t=nw_t(cu.values, h - 1),
                                 누적초과=cc.mean(), 월환산초과=(1 + cc.mean()) ** (1 / h) - 1 if cc.mean() > -1 else np.nan,
                                 t=nw_t(cc.values, h - 1), 이길확률=(dd["ex"] > 0).mean()))
    return pd.DataFrame(rows)


def jt(p, m, h, mask, slip=study.SLIP):
    MR = m["MR"].fillna(0)
    months = list(MR.index)
    sel = p[mask].groupby("ym")["code"].apply(list).to_dict()
    K = m["K"]
    rows, w_prev = [], {}
    for i, ym in enumerate(months[:-1]):
        nxt = months[i + 1]
        cohorts = [sel.get(months[i - k], []) for k in range(h) if i - k >= 0]
        cohorts = [c for c in cohorts if c]
        if not cohorts or ym < min(sel):
            continue
        w = {}
        for c in cohorts:
            for code in c:
                w[code] = w.get(code, 0) + 1 / len(c) / len(cohorts)
        turn = 0.5 * sum(abs(w.get(c, 0) - w_prev.get(c, 0)) for c in set(w) | set(w_prev))
        tax = TAX.get(nxt.year, 0.002)
        cost = turn * (FEE_BUY + FEE_SELL + 2 * slip + tax)
        r = sum(wt * MR.at[nxt, c] for c, wt in w.items() if c in MR.columns)
        rows.append((ym, r - cost, turn, K.get(nxt, np.nan)))
        w_prev = w
    r = pd.DataFrame(rows, columns=["ym", "net", "turn", "kospi"]).set_index("ym")
    return r[r.index <= study.END]


def jt_table(p, m):
    ew_mask = pd.Series(True, index=p.index)
    rows, curves = [], {}
    ew = {h: jt(p, m, h, ew_mask)["net"] for h in (1,)}
    for name, f in SIGNALS.items():
        mask = f(p).fillna(False).astype(bool)
        for h in H:
            r = jt(p, m, h, mask)
            curves[(name, h)] = r["net"]
            for half, sl in (("전체", slice(None)), ("설계 2017-21", slice(None, SPLIT)),
                             ("검증 2022-26", slice(SPLIT + 1, None))):
                x = r.loc[sl]
                n = len(x)
                cagr = (1 + x["net"]).prod() ** (12 / n) - 1
                kc = (1 + x["kospi"]).prod() ** (12 / n) - 1
                ex = x["net"] - x["kospi"]
                eq = (1 + x["net"]).cumprod()
                rows.append(dict(신호=name, 보유개월=h, 구간=half, 연환산=cagr, 코스피=kc, 초과_연=cagr - kc,
                                 초과_t=ex.mean() / ex.std() * np.sqrt(n), 월승률_vs코스피=(ex > 0).mean(),
                                 샤프=x["net"].mean() / x["net"].std() * np.sqrt(12),
                                 MDD=(eq / eq.cummax() - 1).min(), 월회전율=x["turn"].mean()))
    return pd.DataFrame(rows), curves


def main():
    global OUT
    m = mats()
    large = "--large" in sys.argv
    p = entries(min_mcap=1e12) if large else entries()
    if large:
        OUT = os.path.join(OUT, "large")
        os.makedirs(OUT, exist_ok=True)
    print(f"진입 후보 {len(p):,}행, 월 {p['ym'].nunique()}")
    for name, f in SIGNALS.items():
        print(f"  {name}: 월평균 {f(p).fillna(False).astype(bool).groupby(p['ym']).sum().mean():.0f}종목")
    es = event_study(p, m)
    es.to_csv(os.path.join(OUT, "event_horizon.csv"), index=False, encoding="utf-8-sig")
    print("\n[A] 사건연구 — 코스피 대비 누적 초과 (전체 구간)")
    v = es[es["구간"] == "전체"].pivot(index="신호", columns="보유개월", values="누적초과")
    print((v * 100).round(1).to_string())
    print("\n    같은 유니버스 평균 대비 누적 초과 (신호 자체의 힘) — 설계/검증")
    for half in ("설계 2017-21", "검증 2022-26"):
        print(half)
        print((es[es["구간"] == half].pivot(index="신호", columns="보유개월", values="유니버스초과") * 100).round(1).to_string())
    print("\n    이길 확률")
    print(es[es["구간"] == "전체"].pivot(index="신호", columns="보유개월", values="이길확률").round(2).to_string())
    print("\n    설계/검증 누적초과")
    for half in ("설계 2017-21", "검증 2022-26"):
        print(half)
        print((es[es["구간"] == half].pivot(index="신호", columns="보유개월", values="누적초과") * 100).round(1).to_string())

    jtt, curves = jt_table(p, m)
    jtt.to_csv(os.path.join(OUT, "jt_horizon.csv"), index=False, encoding="utf-8-sig")
    pd.to_pickle(curves, os.path.join(OUT, "jt_curves.pkl"))
    print("\n[B] 겹침 포트폴리오 — 비용 후 연환산 초과(코스피 대비)")
    for half in ("전체", "설계 2017-21", "검증 2022-26"):
        print(half)
        print((jtt[jtt["구간"] == half].pivot(index="신호", columns="보유개월", values="초과_연") * 100).round(1).to_string())
    print("\n    전체 구간 연환산 / 회전율")
    print((jtt[jtt["구간"] == "전체"].pivot(index="신호", columns="보유개월", values="연환산") * 100).round(1).to_string())
    print(jtt[jtt["구간"] == "전체"].pivot(index="신호", columns="보유개월", values="월회전율").round(2).to_string())


if __name__ == "__main__":
    main()
