# -*- coding: utf-8 -*-
"""지수와 섞는 비율 — 전략 + 지수(ETF) 혼합의 성과·지수 대비 안정성.

[1] 고정 비율: 지수 비중 0~100% (10%p 간격) × 재조정(매월/분기/연1회/±10%p 띠)
    지표: 연환산, 변동성, 샤프, MDD, 코스피 대비 연 초과, 추적오차, 정보비율,
          **36개월 이동창에서 코스피를 이긴 비율**, 최악의 36개월 상대성과
[2] 고르는 법: 설계구간(2017-21) 샤프 최대 비율 → 검증구간(2022-26)에서 어땠나.
    두 구간이 정반대(설계는 전략 압승, 검증은 지수 압승)라 최적화는 위험하다 —
    두 구간 중 나쁜 쪽을 최대화하는 비율(최소최대)도 함께 본다.
[3] 동적 비율 (사전에 정한 4개)
    상대모멘텀 12M  최근 12개월 전략이 코스피보다 나았으면 지수 30%, 아니면 70%
    상대모멘텀 6M   같은 규칙, 6개월
    상대역추세 12M  반대로(진 쪽을 더 산다) — 부호 확인용
    위험균형 36M    직전 36개월 변동성 역수 비중 (최적화 없음)
비용: 재조정 이동금액 × (전략측 편도 0.22% + ETF측 편도 0.06%, ETF 매도세 면제)
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from streams import load, OUT        # noqa: E402

SPLIT = pd.Period("2021-12", "M")
# --tr: 배당 포함 총수익 — 전략은 DART 배당 복원(dividends.py), 지수는 KODEX 200(분배금 반영) = KOSPI200 TR
TR = "--tr" in sys.argv
IDX = "KOSPI200 TR" if TR else "KOSPI"
STRATS = ("재무모델 TR", "재무+추세6M TR", "재무모델(국면X) TR") if TR else ("재무모델", "재무+추세6M", "재무모델(국면X)")
SUF = "_tr" if TR else ""
COST = 0.0022 + 0.0006
WS = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
HALVES = (("전체", slice(None)), ("설계 2017-21", slice(None, SPLIT)), ("검증 2022-26", slice(SPLIT + 1, None)))


def mix(s, k, target, rebal="M", band=0.1):
    """target: 지수 비중 — float 또는 월별 Series. 월초 비중으로 그 달 수익, 월말 표류 후 재조정 판정."""
    w = None
    out = []
    for i, ym in enumerate(s.index):
        tgt = target if np.isscalar(target) else target.get(ym, np.nan)
        if np.isnan(tgt):
            tgt = 0.5
        if w is None:
            w, cost = tgt, 0.0
        else:
            do = (rebal == "M" or (rebal == "Q" and ym.month in (1, 4, 7, 10))
                  or (rebal == "Y" and ym.month == 1) or (rebal == "B" and abs(w - tgt) > band)
                  or not np.isscalar(target) and rebal == "M")
            cost = abs(tgt - w) * COST if do else 0.0
            w = tgt if do else w
        r = w * k.iloc[i] + (1 - w) * s.iloc[i] - cost
        # 표류
        w = w * (1 + k.iloc[i]) / (1 + w * k.iloc[i] + (1 - w) * s.iloc[i])
        out.append(r)
    return pd.Series(out, index=s.index)


def metrics(r, k):
    n = len(r)
    cagr = (1 + r).prod() ** (12 / n) - 1
    kc = (1 + k).prod() ** (12 / n) - 1
    eq = (1 + r).cumprod()
    ex = r - k
    te = ex.std() * np.sqrt(12)
    o = dict(연환산=cagr, 변동성=r.std() * np.sqrt(12), 샤프=r.mean() / r.std() * np.sqrt(12),
             MDD=(eq / eq.cummax() - 1).min(), 코스피초과_연=cagr - kc, 추적오차=te,
             정보비율=ex.mean() * 12 / te if te > 0 else np.nan)
    for L in (12, 36):
        if n > L:
            a = (1 + r).rolling(L).apply(np.prod, raw=True)
            b = (1 + k).rolling(L).apply(np.prod, raw=True)
            rel = (a / b).dropna()
            o[f"{L}M창_코스피승률"] = (rel > 1).mean()
            o[f"최악{L}M_상대"] = rel.min() - 1
    return o


def fixed_grid(d, strat):
    rows = []
    for rb in ("M", "Q", "Y", "B"):
        for w in WS:
            r = mix(d[strat], d[IDX], w, rb)
            for h, sl in HALVES:
                rows.append(dict(전략=strat, 재조정=rb, 지수비중=w, 구간=h, **metrics(r.loc[sl], d[IDX].loc[sl])))
    return pd.DataFrame(rows)


def dynamic(d, strat):
    s, k = d[strat], d[IDX]
    rows, curves = [], {}

    def trail(x, L):
        return (1 + x).rolling(L).apply(np.prod, raw=True).shift(1)     # 직전 L개월(이번 달 미포함)

    rules = {}
    for L in (12, 6):
        better = trail(s, L) > trail(k, L)
        rules[f"상대모멘텀 {L}M"] = pd.Series(np.where(better, 0.3, 0.7), index=s.index).where(trail(s, L).notna())
    better = trail(s, 12) > trail(k, 12)
    rules["상대역추세 12M"] = pd.Series(np.where(better, 0.7, 0.3), index=s.index).where(trail(s, 12).notna())
    vs, vk = s.rolling(36, min_periods=24).std().shift(1), k.rolling(36, min_periods=24).std().shift(1)
    rules["위험균형 36M"] = (1 / vk) / (1 / vk + 1 / vs)
    for nm, tgt in rules.items():
        r = mix(s, k, tgt.fillna(0.5), "M")
        curves[nm] = r
        for h, sl in HALVES:
            rows.append(dict(전략=strat, 규칙=nm, 평균지수비중=tgt.loc[sl].fillna(0.5).mean(), 구간=h,
                             **metrics(r.loc[sl], k.loc[sl])))
    return pd.DataFrame(rows), curves


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = load()
    print(f"{d.index.min()} ~ {d.index.max()} ({len(d)}개월)")
    allg, alld = [], []
    print(f"지수 = {IDX}")
    for strat in STRATS:
        g = fixed_grid(d, strat)
        allg.append(g)
        m = g[g["재조정"] == "M"]
        print(f"\n===== {strat} + 지수 (매월 재조정) =====")
        for h, _ in HALVES:
            x = m[m["구간"] == h].set_index("지수비중")
            print(f"-- {h}")
            cols = ["연환산", "변동성", "샤프", "MDD", "코스피초과_연", "추적오차", "정보비율", "36M창_코스피승률", "최악36M_상대"]
            print(x[[c for c in cols if c in x]].round(3).to_string())
        # 고르는 법
        des = m[m["구간"] == "설계 2017-21"].set_index("지수비중")
        tes = m[m["구간"] == "검증 2022-26"].set_index("지수비중")
        w_sh = des["샤프"].idxmax()
        mm = pd.concat([des["샤프"], tes["샤프"]], axis=1).min(axis=1)
        w_mm = mm.idxmax()
        print(f"  설계 샤프 최대 비율 = 지수 {w_sh:.0%} → 검증 샤프 {tes.loc[w_sh,'샤프']:.2f}, 연 {tes.loc[w_sh,'연환산']:.3f}")
        print(f"  두 구간 중 나쁜 쪽 샤프 최대(최소최대) = 지수 {w_mm:.0%} → 설계 {des.loc[w_mm,'샤프']:.2f} / 검증 {tes.loc[w_mm,'샤프']:.2f}")
        dy, _ = dynamic(d, strat)
        alld.append(dy)
        print("  동적 비율:")
        print(dy.pivot(index="규칙", columns="구간", values=["연환산", "샤프", "코스피초과_연"]).round(3).to_string())
        print("  재조정 주기 비교 (지수 50%, 전체):")
        print(g[(g["지수비중"] == 0.5) & (g["구간"] == "전체")].set_index("재조정")[["연환산", "샤프", "MDD"]].round(3).to_string())
    pd.concat(allg).to_csv(os.path.join(OUT, f"mix_fixed{SUF}.csv"), index=False, encoding="utf-8-sig")
    pd.concat(alld).to_csv(os.path.join(OUT, f"mix_dynamic{SUF}.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
