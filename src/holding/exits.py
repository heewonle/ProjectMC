# -*- coding: utf-8 -*-
"""보유기간을 종목마다 자동으로 정할 수 있나 — 청산 규칙 비교와 수명 예측.

진입(종목이 새로 신호에 들어온 달 말에 매수) 후 언제 팔지를 규칙으로 정한다.
  고정 h개월           1, 3, 6, 12, 24
  추세 이탈            월말 종가가 200일선 아래 or 200일선 하락 전환
  추세 이탈+최대 12개월 (C2: 13개월 넘은 추세는 다음 달 수익이 음수)
  추적 손절            진입 후 최고 월말 종가 대비 -20% / -30%
  신호 소멸            재무 점수가 상위 40% 밖으로 밀리거나 추세 이탈
  예측 수명            [E] 진입 시점 특성으로 설계구간에서 학습한 추세 수명만큼 보유

포트폴리오 = 열려 있는 포지션 동일가중(매월). 비용은 비중 변화로. 월 단위 판정.

[E] 수명 예측: 진입 특성(200일선 괴리, 12-1 모멘텀, 60일 변동성, 시총, 재무 점수, 시장관심,
    업종 모멘텀, 52주 고가 근접) → log(추세 수명) 선형회귀를 설계구간 진입으로 적합,
    검증구간 진입에서 예측-실제 순위상관을 잰다. 0에 가까우면 '진입 순간에 수명을 잴 수 없다'.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import mats, entries, OUT       # noqa: E402
import study                               # noqa: E402
from engine import TAX, FEE_BUY, FEE_SELL  # noqa: E402

FEATS = ["gap", "mom12_1", "vol60", "lmcap", "BCD", "LA", "sector_mom", "near52"]

ENTRY = {
    "새 추세 시작(200일선 돌파)": lambda p: (p["trend"] == 1) & (p["trend_prev"] == 0),
    "재무 상위 20% × 새 추세": lambda p: (p["bcd_rank"] >= 0.8) & (p["trend"] == 1) & (p["trend_prev"] == 0),
    "재무 상위 20% + 추세(신규 편입)": "state",
}


def build(p):
    p = p.copy()
    p["lmcap"] = np.log(p["mcap"])
    st = (p["bcd_rank"] >= 0.8) & (p["trend"] == 1)
    p["_st"] = st
    prev = p.set_index(["ym", "code"])["_st"]
    key = list(zip(p["ym"] - 1, p["code"]))
    p["_st_prev"] = prev.reindex(key).fillna(False).values
    return p


def entry_rows(p, name):
    f = ENTRY[name]
    if f == "state":
        return p[p["_st"] & ~p["_st_prev"]]
    return p[f(p).fillna(False).astype(bool)]


def realized_life(e, m):
    """진입 후 추세 상태가 몇 달 이어졌나(진입월 포함)."""
    TR = m["TR"].fillna(0).values
    months = list(m["TR"].index)
    pos = {ym: i for i, ym in enumerate(months)}
    cols = m["TR"].columns
    out = []
    for ym, code in zip(e["ym"], e["code"]):
        i, j = pos[ym], cols.get_loc(code)
        k = i
        while k + 1 < len(months) and TR[k + 1, j] == 1:
            k += 1
        out.append((k - i + 1, k + 1 >= len(months)))
    return np.array(out)


def simulate(p, m, ent, rule, slip=study.SLIP, pred=None):
    """rule(ent_row, age, info) -> True 면 그 달 말에 판다."""
    MR = m["MR"].fillna(0)
    TR = m["TR"].fillna(0)
    Pm = m["Pm"]
    months = [ym for ym in MR.index if ym <= study.END + 1]
    bcd = p.set_index(["ym", "code"])["bcd_rank"]
    byym = ent.groupby("ym")
    open_pos = {}            # code -> dict(entry ym, peak, age, hold)
    rows, w_prev, held_lens = [], {}, []
    for i, ym in enumerate(months[:-1]):
        nxt = months[i + 1]
        # 1) 기존 포지션 청산 판정 (월말)
        for c in list(open_pos):
            o = open_pos[c]
            o["age"] += 1
            px = Pm.at[ym, c] if c in Pm.columns else np.nan
            if np.isfinite(px):
                o["peak"] = max(o["peak"], px)
            info = dict(tr=TR.at[ym, c], px=px, peak=o["peak"], bcd=bcd.get((ym, c), np.nan), hold=o["hold"])
            if not np.isfinite(px) or rule(o["age"], info):
                held_lens.append(o["age"])
                del open_pos[c]
        # 2) 신규 진입
        if ym in byym.groups and ym <= study.END:
            for _, r in byym.get_group(ym).iterrows():
                if r["code"] not in open_pos:
                    h = pred.get((ym, r["code"]), 6) if pred is not None else None
                    open_pos[r["code"]] = dict(age=0, peak=r["px"], hold=h)
        if not open_pos:
            rows.append((ym, 0.0, 0.0, 0))
            w_prev = {}
            continue
        w = {c: 1 / len(open_pos) for c in open_pos}
        turn = 0.5 * sum(abs(w.get(c, 0) - w_prev.get(c, 0)) for c in set(w) | set(w_prev))
        cost = turn * (FEE_BUY + FEE_SELL + 2 * slip + TAX.get(nxt.year, 0.002))
        r = sum(wt * MR.at[nxt, c] for c, wt in w.items())
        rows.append((ym, r - cost, turn, len(open_pos)))
        w_prev = w
    r = pd.DataFrame(rows, columns=["ym", "net", "turn", "n"]).set_index("ym")
    r = r[(r.index >= ent["ym"].min()) & (r.index <= study.END)]
    return r, np.mean(held_lens) if held_lens else np.nan


RULES = {
    "고정 1개월": lambda a, i: a >= 1,
    "고정 3개월": lambda a, i: a >= 3,
    "고정 6개월": lambda a, i: a >= 6,
    "고정 12개월": lambda a, i: a >= 12,
    "고정 24개월": lambda a, i: a >= 24,
    "추세 이탈": lambda a, i: i["tr"] != 1,
    "추세 이탈 or 12개월": lambda a, i: i["tr"] != 1 or a >= 12,
    "추적손절 -20%": lambda a, i: i["px"] <= 0.8 * i["peak"] or a >= 36,
    "추적손절 -30%": lambda a, i: i["px"] <= 0.7 * i["peak"] or a >= 36,
    "신호 소멸(재무 상위40% 밖 or 추세 이탈)": lambda a, i: i["tr"] != 1 or not (i["bcd"] >= 0.6),
    "예측 수명만큼": lambda a, i: a >= i["hold"],
    # 결과를 본 뒤 만든 규칙(사후) — 보고서에 그렇게 표시한다
    "[사후] 최소6·추세이탈·최대12": lambda a, i: a >= 12 or (a >= 6 and i["tr"] != 1),
}


def predict_life(p, m):
    """[E] 설계구간 진입으로 log(수명) 회귀 → 모든 진입의 예측 수명."""
    e = p[(p["trend"] == 1) & (p["trend_prev"] == 0)].dropna(subset=FEATS).copy()
    life = realized_life(e, m)
    e["life"], e["cens"] = life[:, 0], life[:, 1].astype(bool)
    tr = e[(e["ym"] <= study.SPLIT) & ~e["cens"]]
    mu, sd = tr[FEATS].mean(), tr[FEATS].std()
    X = lambda d: np.column_stack([np.ones(len(d)), ((d[FEATS] - mu) / sd).clip(-4, 4).values])
    beta, *_ = np.linalg.lstsq(X(tr), np.log(tr["life"]), rcond=None)
    e["pred"] = np.exp(X(e) @ beta)
    te = e[(e["ym"] > study.SPLIT) & ~e["cens"]]
    rho_in = tr["life"].rank().corr(pd.Series(X(tr) @ beta, index=tr.index).rank())
    rho_out = te["life"].rank().corr(te["pred"].rank())
    coef = pd.Series(beta[1:], index=FEATS)
    # 예측 5분위별 실제 수명
    te = te.assign(q=pd.qcut(te["pred"].rank(method="first"), 5, labels=False) + 1)
    by_q = te.groupby("q").agg(예측=("pred", "mean"), 실제평균=("life", "mean"), 실제중앙=("life", "median"),
                               n=("life", "size"))
    return e, dict(설계_순위상관=rho_in, 검증_순위상관=rho_out, n_train=len(tr), n_test=len(te)), coef, by_q


def main():
    m = mats()
    p = build(entries())
    e_all, fit, coef, by_q = predict_life(p, m)
    print("[E] 추세 수명 예측 (진입 시점 특성 → log 수명, 설계구간 적합)")
    print(f"  설계 순위상관 {fit['설계_순위상관']:.3f}  검증 순위상관 {fit['검증_순위상관']:.3f}  "
          f"(학습 {fit['n_train']}, 검증 {fit['n_test']})")
    print("  계수(표준화):", coef.round(3).to_dict())
    print("  검증구간 예측 5분위별 실제 수명:")
    print(by_q.round(2).to_string())
    pd.DataFrame([fit]).to_csv(os.path.join(OUT, "life_predict_fit.csv"), index=False, encoding="utf-8-sig")
    by_q.to_csv(os.path.join(OUT, "life_predict_quintiles.csv"), encoding="utf-8-sig")
    coef.to_csv(os.path.join(OUT, "life_predict_coef.csv"), encoding="utf-8-sig")
    pred = {(r.ym, r.code): int(np.clip(round(r.pred), 1, 24)) for r in e_all.itertuples()}

    K = study.index_monthly()["KOSPI"]
    uni = p.groupby("ym")["fwd"].mean()
    rows = []
    for en in ENTRY:
        ent = entry_rows(p, en)
        print(f"\n== 진입: {en} (월평균 {ent.groupby('ym').size().mean():.1f}건)")
        for rn, rule in RULES.items():
            r, hold = simulate(p, m, ent, rule, pred=pred)
            for half, sl in (("전체", slice(None)), ("설계 2017-21", slice(None, study.SPLIT)),
                             ("검증 2022-26", slice(study.SPLIT + 1, None))):
                x = r.loc[sl]
                n = len(x)
                k, u = K.reindex(x.index), uni.reindex(x.index)
                cagr = (1 + x["net"]).prod() ** (12 / n) - 1
                eq = (1 + x["net"]).cumprod()
                rows.append(dict(진입=en, 청산=rn, 구간=half, 평균보유월=hold, 평균종목수=x["n"].mean(),
                                 연환산=cagr, 코스피초과_연=cagr - ((1 + k).prod() ** (12 / n) - 1),
                                 유니버스초과_연=(x["net"] - u).mean() * 12,
                                 유니버스초과_t=(x["net"] - u).mean() / (x["net"] - u).std() * np.sqrt(n),
                                 샤프=x["net"].mean() / x["net"].std() * np.sqrt(12),
                                 MDD=(eq / eq.cummax() - 1).min(), 월회전율=x["turn"].mean()))
            z = [q for q in rows if q["진입"] == en and q["청산"] == rn]
            print(f"  {rn:<28} 보유 {hold:4.1f}개월 | " + " | ".join(
                f"{q['구간'][:2]} 연{q['연환산']*100:5.1f}% 유니버스대비{q['유니버스초과_연']*100:+5.1f}%p 코스피대비{q['코스피초과_연']*100:+6.1f}%p"
                for q in z))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "exit_rules.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
