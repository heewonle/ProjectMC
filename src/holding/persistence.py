# -*- coding: utf-8 -*-
"""추세는 얼마나 이어지나 — 200일선 추세 구간의 수명과 나이별 다음 달 수익.

추세 상태(월말): 종가 > 200일선, 200일선이 한 달 전보다 높음.
구간: 상태가 꺼져 있다 켜진 달(유니버스 안에서 시작)부터 처음 꺼지는 달까지.

[C1] 수명 분포 — 카플란-마이어 생존곡선(자료 끝에서 잘린 구간은 중도절단), 중앙값, 해저드
[C2] 나이별 다음 달 초과수익 — 추세가 a개월째 살아 있는 종목의 다음 달 수익(유니버스 평균 대비, 코스피 대비)
     추세를 '오래 탈수록' 좋아지나, 나빠지나? 재무 상위 종목과 나머지로 나눠 본다.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import mats, entries, OUT       # noqa: E402
import study                               # noqa: E402


def episodes(p, m):
    TR = m["TR"].fillna(0).astype(int)
    months = list(TR.index)
    pos = {ym: i for i, ym in enumerate(months)}
    st = p[(p["trend"] == 1) & (p["trend_prev"] == 0)]
    A = TR.values
    rows = []
    for ym, code, bcd in zip(st["ym"], st["code"], st["bcd_rank"]):
        j = TR.columns.get_loc(code)
        i = pos[ym]
        k = i
        while k + 1 < len(months) and A[k + 1, j] == 1:
            k += 1
        dur = k - i + 1
        cens = k + 1 >= len(months)
        rows.append((ym, code, dur, cens, bcd))
    return pd.DataFrame(rows, columns=["ym", "code", "dur", "censored", "bcd_rank"])


def km(d):
    """카플란-마이어 S(t) for t=1..48."""
    out = []
    S = 1.0
    for t in range(1, 49):
        at_risk = (d["dur"] >= t).sum()
        ended = ((d["dur"] == t) & ~d["censored"]).sum()
        if at_risk == 0:
            break
        h = ended / at_risk
        S *= 1 - h
        out.append((t, at_risk, h, S))
    return pd.DataFrame(out, columns=["개월", "위험집합", "해저드", "생존"])


def age_returns(p, m):
    """유니버스 안 추세 상태 종목-월에 '추세 나이'를 붙이고 다음 달 수익을 본다."""
    TR = m["TR"].fillna(0).astype(int)
    age = TR.copy() * 0
    A = TR.values
    G = np.zeros_like(A)
    for i in range(len(TR)):
        G[i] = np.where(A[i] == 1, (G[i - 1] + 1) if i > 0 else 1, 0)
    age = pd.DataFrame(G, index=TR.index, columns=TR.columns).stack()
    x = p.copy()
    x["age"] = age.reindex(list(zip(x["ym"], x["code"]))).values
    x["uni"] = x.groupby("ym")["fwd"].transform("mean")
    K = study.index_monthly()["KOSPI"]
    x["k"] = x["ym"].map(K)
    x = x[x["age"] >= 1]
    x["age_b"] = pd.cut(x["age"], [0, 1, 2, 3, 6, 12, 24, 999],
                        labels=["1", "2", "3", "4-6", "7-12", "13-24", "25+"])
    x["fund"] = np.where(x["bcd_rank"] >= 0.8, "재무 상위 20%", "나머지")
    rows = []
    for half, sl in (("전체", (None, None)), ("설계 2017-21", (None, study.SPLIT)),
                     ("검증 2022-26", (study.SPLIT + 1, None))):
        y = x
        if sl[0] is not None:
            y = y[y["ym"] >= sl[0]]
        if sl[1] is not None:
            y = y[y["ym"] <= sl[1]]
        for (f, a), g in y.groupby(["fund", "age_b"], observed=True):
            mm = g.groupby("ym").apply(lambda t: pd.Series({"u": (t["fwd"] - t["uni"]).mean(),
                                                            "k": (t["fwd"] - t["k"]).mean()}))
            rows.append(dict(구간=half, 종목군=f, 추세나이=str(a), 관측=len(g),
                             유니버스초과_월=mm["u"].mean(), t=mm["u"].mean() / mm["u"].std() * np.sqrt(len(mm)),
                             코스피초과_월=mm["k"].mean()))
    return pd.DataFrame(rows)


def main():
    m = mats()
    p = entries()
    e = episodes(p, m)
    e.to_csv(os.path.join(OUT, "trend_episodes.csv"), index=False, encoding="utf-8-sig")
    print(f"[C1] 추세 구간 {len(e):,}개 (중도절단 {e['censored'].mean():.1%})")
    rows = []
    for nm, d in (("전체", e), ("재무 상위 20%", e[e["bcd_rank"] >= 0.8]), ("나머지", e[e["bcd_rank"] < 0.8]),
                  ("설계 2017-21 시작", e[e["ym"] <= study.SPLIT]), ("검증 2022-26 시작", e[e["ym"] > study.SPLIT])):
        k = km(d)
        med = k.loc[k["생존"] <= 0.5, "개월"].min()
        rows.append(dict(구분=nm, 구간수=len(d), 중앙수명=med,
                         **{f"S({t})": k.loc[k["개월"] == t, "생존"].iloc[0] for t in (1, 3, 6, 12, 24)}))
        if nm == "전체":
            k.to_csv(os.path.join(OUT, "trend_survival.csv"), index=False, encoding="utf-8-sig")
            print(k.head(24).round(3).to_string(index=False))
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(OUT, "trend_life.csv"), index=False, encoding="utf-8-sig")
    print(s.round(3).to_string(index=False))

    a = age_returns(p, m)
    a.to_csv(os.path.join(OUT, "trend_age_returns.csv"), index=False, encoding="utf-8-sig")
    print("\n[C2] 추세 나이별 다음 달 초과수익 (월%, 유니버스 평균 대비)")
    for half in ("전체", "설계 2017-21", "검증 2022-26"):
        v = a[a["구간"] == half].pivot(index="종목군", columns="추세나이", values="유니버스초과_월") * 100
        t = a[a["구간"] == half].pivot(index="종목군", columns="추세나이", values="t")
        print(half)
        print(v[["1", "2", "3", "4-6", "7-12", "13-24", "25+"]].round(2).to_string())
        print(t[["1", "2", "3", "4-6", "7-12", "13-24", "25+"]].round(1).to_string())


if __name__ == "__main__":
    main()
