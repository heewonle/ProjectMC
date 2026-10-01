# -*- coding: utf-8 -*-
"""투자자식 종목 선별 — 네 질문이 실제로 수익을 예측하는가 (2017-05 ~ 2026-08, 월 재조정).

투자자의 사고 순서
  A '이 업종에 돈이 몰리나'  →  B '이 회사는 안전한가'  →  C '크고 있나'  →  D '그런데도 싼가'

검정
  1. 렌즈별 5분위 — 각 질문의 점수만으로 나눈 5개 포트폴리오의 익월 수익(동일가중, 비용 전)
  2. 세부 지표 순위상관(IC) — 어떤 지표가 정보를 가졌나
  3. 전략 비교 (상위 20종목, 비용 후)
       유니버스 동일가중 / 저평가만 / 투자자 깔때기(A→B→C→D) / 4렌즈 합산 / 렌즈 하나씩 뺀 깔때기
  4. 설계구간(2017-2021) vs 검증구간(2022-2026) — 규칙은 **미리 정한 값**이다(아래 RULES).
     격자 탐색은 민감도로만 보여준다.

**사전에 정한 규칙** (돌려보기 전에 고정. 바꾸면 보고서에 적는다)
  유니버스  월말 실제 종가 ≥ 1,000원, 20일 평균 거래대금 ≥ 5억, 시총 ≥ 500억,
            월말 거래일에 거래, 스팩·외국기업·금융업 제외, 재무 보고서 9개월 이내,
            네 렌즈 점수가 모두 계산됨(= 상장 후 재무 이력 1년 이상)
  A 통과   업종(KSIC 2자리) 6개월 수익 중앙값이 전 업종 상위 50%
  B 통과   자본>0, 부채비율<200%, 유동비율>100%, 영업현금흐름(TTM)>0,
           이자보상배율>3 (차입이자 없음은 통과)
  C 통과   매출(TTM) 전년比 증가, 영업이익(TTM) 전년比 증가
  D 순위   E/P·B/P·S/P·EBIT/EV·CFO/P 의 **업종 내** 백분위 평균 → 상위 20
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import INTERIM, RESULTS
from engine import TAX, FEE_BUY, FEE_SELL

OUT = os.path.join(RESULTS, "fundamental")
SLIP = 0.0010            # 편도. 월말 종가 동시호가지만 보수적으로(run_factors.py 와 동일)
START, END = pd.Period("2017-04", "M"), pd.Period("2026-07", "M")   # 결과월 2017-05 ~ 2026-08
SPLIT = pd.Period("2021-12", "M")
N_HOLD = 20

LENS = {
    "A": ["sector_mom", "mom6_1", "val_trend"],
    "B": ["neg_debt_ratio", "cur_ratio", "int_cov_r", "neg_accrual", "fscore"],
    "C": ["rev_g", "op_g", "roe", "d_roe"],
    "D": ["ep_s", "bp_s", "sp_s", "ebit_ev_s", "cfp_s"],
}
LENS_NAME = {"A": "A 시장 관심", "B": "B 재무 안정성", "C": "C 성장성", "D": "D 저평가(업종 내)"}
METRIC_NAME = {
    "sector_mom": "업종 6개월 수익", "mom6_1": "종목 6-1개월 모멘텀", "val_trend": "거래대금 추세(20d/120d)",
    "neg_debt_ratio": "낮은 부채비율", "cur_ratio": "유동비율", "int_cov_r": "이자보상배율",
    "neg_accrual": "낮은 발생액", "fscore": "Piotroski F-score",
    "rev_g": "매출 증가율", "op_g": "영업이익 증분/자산", "roe": "ROE", "d_roe": "ROE 변화",
    "ep_s": "E/P(업종 내)", "bp_s": "B/P(업종 내)", "sp_s": "S/P(업종 내)",
    "ebit_ev_s": "EBIT/EV(업종 내)", "cfp_s": "CFO/P(업종 내)",
    "ep": "E/P", "bp": "B/P", "sp": "S/P", "ebit_ev": "EBIT/EV", "cfp": "CFO/P",
}


# ── 데이터 ───────────────────────────────────────────────────────────
def load(min_val=5e8, min_mcap=5e10, live=False, panel=None):
    p = panel if panel is not None else pd.read_parquet(os.path.join(INTERIM, "fund_panel.parquet"))
    if live:
        # 실매매: 가장 최근 월만. 월말이 아직 안 왔으니 '자료 마지막 거래일에 거래' 로 대신한다.
        p = p[p["ym"] == p["ym"].max()].copy()
        p["traded_last"] = p["date"] == p["date"].max()
        p["fwd"] = 0.0
    else:
        p = p[(p["ym"] >= START) & (p["ym"] <= END)].copy()
    u = (p["traded_last"] & (p["px_actual"] >= 1000) & (p["val20_k"] >= min_val)
         & (p["mcap"] >= min_mcap) & p["fwd"].notna()
         & ~p["name"].fillna("").str.contains("스팩|기업인수목적")
         & ~p["sector"].isin(["64", "65", "66"]))
    p = p[u].copy()
    # 업종 모멘텀: 유니버스 안 같은 업종 종목 6개월 수익 중앙값(5종목 이상)
    sm = p.groupby(["ym", "sector"])["ret6"].agg(["median", "size"])
    sm = sm[sm["size"] >= 5]["median"].rename("sector_mom")
    p = p.join(sm, on=["ym", "sector"])
    # 방향 맞추기 (클수록 좋게)
    p["neg_debt_ratio"] = np.where(p["equity"] > 0, -p["debt_ratio"], -1e9)
    p["int_cov_r"] = p["int_cov"].fillna(1e6)           # 이자비용 없음 = 최고
    p["neg_accrual"] = -p["accrual"]
    # 업종 내 백분위 (업종이 작으면 전체 순위로 대체)
    for c in ("ep", "bp", "sp", "ebit_ev", "cfp"):
        r_all = p.groupby("ym")[c].rank(pct=True)
        r_sec = p.groupby(["ym", "sector"])[c].rank(pct=True)
        n_sec = p.groupby(["ym", "sector"])[c].transform("count")
        p[c + "_s"] = np.where(n_sec >= 5, r_sec, r_all)
    # 렌즈 점수 = 세부 지표 백분위 평균 (절반 이상 있어야)
    for k, cols in LENS.items():
        r = pd.concat([p.groupby("ym")[c].rank(pct=True) for c in cols], axis=1)
        p["L" + k] = r.mean(axis=1).where(r.notna().sum(axis=1) >= (len(cols) + 1) // 2)
    # 네 렌즈가 모두 계산되는 종목만 — 상장 1년 미만은 성장·밸류가 비어 안정성 점수만으로
    # 합산 상위에 올라왔다(공모 직후 현금 많고 부채 없음 → B 최상위 → 이후 부진).
    # 모든 전략에 똑같이 적용한다.
    p = p.dropna(subset=["LA", "LB", "LC", "LD"]).copy()
    p["tax"] = p["ym"].dt.year.map(TAX).fillna(0.0020)
    return p


def passes(p):
    a = p["sector_mom"] >= p.groupby("ym")["sector_mom"].transform("median")
    b = ((p["equity"] > 0) & (p["debt_ratio"] < 2.0) & (p["cur_ratio"] > 1.0)
         & (p["cfo_ttm"] > 0) & (p["int_cov"].isna() | (p["int_cov"] > 3)))
    c = (p["rev_g"] > 0) & (p["op_g"] > 0)
    return a.fillna(False), b.fillna(False), c.fillna(False)


# ── 포트폴리오 ──────────────────────────────────────────────────────
def run(p, picks, delist_pen=0.0, slip=SLIP, weights=None):
    """picks: {ym: [codes]} → 월 순수익 Series. 보유 비중 표류를 반영한 실제 회전율로 비용."""
    fwd = p.set_index(["ym", "code"])["fwd"]
    dl = p.set_index(["ym", "code"])["delist_next"]
    tax = p.groupby("ym")["tax"].first()
    rows, w_prev = [], {}
    for ym in sorted(picks):
        codes = picks[ym]
        if not codes:
            rows.append((ym, 0.0, 0.0, 0.0, 0))
            w_prev = {}
            continue
        w = weights[ym] if weights else {c: 1 / len(codes) for c in codes}
        buy = sum(max(w.get(c, 0) - w_prev.get(c, 0), 0) for c in set(w) | set(w_prev))
        sell = sum(max(w_prev.get(c, 0) - w.get(c, 0), 0) for c in set(w) | set(w_prev))
        cost = buy * (FEE_BUY + slip) + sell * (FEE_SELL + slip + tax.get(ym, 0.002))
        r = {c: fwd.get((ym, c), 0.0) - (delist_pen if dl.get((ym, c), False) else 0.0) for c in w}
        gross = sum(w[c] * r[c] for c in w)
        # 표류: 월말 비중
        tot = sum(w[c] * (1 + r[c]) for c in w)
        w_prev = {c: w[c] * (1 + r[c]) / tot for c in w} if tot > 0 else {}
        rows.append((ym, gross, gross - cost, buy, len(codes)))
    r = pd.DataFrame(rows, columns=["ym", "gross", "net", "turn", "n"]).set_index("ym")
    return r


def stats(r, bench=None, col="net"):
    x = r[col].dropna()
    n = len(x)
    eq = (1 + x).cumprod()
    cagr = eq.iloc[-1] ** (12 / n) - 1
    vol = x.std() * np.sqrt(12)
    dd = (eq / eq.cummax() - 1).min()
    out = dict(개월=n, 연환산=cagr, 변동성=vol, 샤프=x.mean() / x.std() * np.sqrt(12),
               MDD=dd, 최악월=x.min(), 승률=(x > 0).mean(), 월회전율=r["turn"].mean() if "turn" in r else np.nan,
               평균종목수=r["n"].mean() if "n" in r else np.nan)
    if bench is not None:
        b = bench.reindex(x.index)
        ex = x - b
        out.update(초과_연=ex.mean() * 12, 초과_t=ex.mean() / ex.std() * np.sqrt(n),
                   베타=np.cov(x, b)[0, 1] / b.var())
    return out


def index_monthly():
    p = os.path.join(INTERIM, "index_monthly.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    from benchmarks import index_series
    out = {}
    for sym in ("KOSPI", "KOSDAQ"):
        s = index_series(sym, start="20150101")
        m = s.groupby(s.index.to_period("M")).last()
        out[sym] = m.pct_change().shift(-1)        # ym 의 '익월' 수익 — 패널 fwd 와 같은 정렬
        out[sym + "_lvl"] = m
    df = pd.DataFrame(out)
    df.to_parquet(p)
    return df


def top(p, mask, score, n=N_HOLD):
    x = p[mask & p[score].notna()]
    x = x.sort_values(["ym", score], ascending=[True, False])
    return {ym: g["code"].head(n).tolist() for ym, g in x.groupby("ym")} | \
           {ym: [] for ym in p["ym"].unique() if ym not in set(x["ym"])}


# ── 검정 ─────────────────────────────────────────────────────────────
def quintiles(p):
    rows = []
    for k in LENS:
        x = p.dropna(subset=["L" + k])
        x = x.assign(q=x.groupby("ym")["L" + k].transform(
            lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1))
        m = x.groupby(["ym", "q"])["fwd"].mean().unstack()
        spread = m[5] - m[1]
        for half, sl in (("전체", slice(None)), ("설계 2017-21", slice(None, SPLIT)),
                         ("검증 2022-26", slice(SPLIT + 1, None))):
            mm, sp = m.loc[sl], spread.loc[sl]
            rows.append(dict(렌즈=LENS_NAME[k], 구간=half,
                             **{f"Q{i}": mm[i].mean() for i in range(1, 6)},
                             Q5_Q1=sp.mean(), t=sp.mean() / sp.std() * np.sqrt(len(sp)),
                             단조=int(np.all(np.diff(mm.mean().values) > 0))))
    return pd.DataFrame(rows)


def ics(p):
    rows = []
    cols = [c for cols in LENS.values() for c in cols] + ["ep", "bp", "sp", "ebit_ev", "cfp"]
    for c in cols:
        ic = p.groupby("ym")[[c, "fwd"]].apply(
            lambda g: g[c].rank().corr(g["fwd"].rank()) if g[c].notna().sum() > 30 else np.nan).dropna()
        a, b = ic.loc[:SPLIT], ic.loc[SPLIT + 1:]
        rows.append(dict(지표=METRIC_NAME.get(c, c), 코드=c, IC=ic.mean(), t=ic.mean() / ic.std() * np.sqrt(len(ic)),
                         IC_설계=a.mean(), IC_검증=b.mean(), 양수월비율=(ic > 0).mean()))
    return pd.DataFrame(rows)


def strategies(p, idx):
    a, b, c = passes(p)
    p = p.assign(comp=p[["LA", "LB", "LC", "LD"]].mean(axis=1))
    allm = pd.Series(True, index=p.index)
    S = {
        "유니버스 동일가중": {ym: g["code"].tolist() for ym, g in p.groupby("ym")},
        "D 저평가만": top(p, allm, "LD"),
        "깔때기 A→B→C→D": top(p, a & b & c, "LD"),
        "4렌즈 합산 점수": top(p, allm, "comp"),
        "깔때기 − A(시장관심 빼기)": top(p, b & c, "LD"),
        "깔때기 − B(안정성 빼기)": top(p, a & c, "LD"),
        "깔때기 − C(성장성 빼기)": top(p, a & b, "LD"),
        "깔때기 − D(저평가 대신 합산점수)": top(p, a & b & c, "comp"),
        "B→C→D (안정·성장 후 저평가)": top(p, b & c, "LD"),
    }
    kospi = idx["KOSPI"]
    rows, curves = [], {}
    for name, picks in S.items():
        r = run(p, picks)
        curves[name] = r["net"]
        for half, sl in (("전체", slice(None)), ("설계 2017-21", slice(None, SPLIT)),
                         ("검증 2022-26", slice(SPLIT + 1, None))):
            rows.append(dict(전략=name, 구간=half, **stats(r.loc[sl], kospi)))
    for sym in ("KOSPI", "KOSDAQ"):
        s = idx[sym].reindex(sorted(p["ym"].unique()))
        curves[sym + " 지수"] = s
        r = pd.DataFrame({"net": s, "turn": 0.0, "n": np.nan})
        for half, sl in (("전체", slice(None)), ("설계 2017-21", slice(None, SPLIT)),
                         ("검증 2022-26", slice(SPLIT + 1, None))):
            rows.append(dict(전략=sym + " 지수", 구간=half, **stats(r.loc[sl], kospi)))
    return pd.DataFrame(rows), pd.DataFrame(curves), S


def candidate_grid(p):
    """후보 설계 8종 × 보유 20/30/50 = 24회 시행. 설계구간 샤프로 고르고 검증구간을 본다.

    첫 결과에서 '시장 관심(A)'이 역방향으로 드러나 A 를 '과열 제외'(상위 20% 빼기)로
    재해석한 후보를 넣었다. 그 판단은 설계구간 5분위(A 의 Q5 가 최악)만으로도 나온다.
    """
    a, b, c = passes(p)
    p = p.assign(CD=p[["LC", "LD"]].mean(axis=1), BCD=p[["LB", "LC", "LD"]].mean(axis=1),
                 hot=p.groupby("ym")["LA"].rank(pct=True) > 0.8)
    ew = run(p, {ym: g["code"].tolist() for ym, g in p.groupby("ym")})["net"]
    allm, cool = pd.Series(True, index=p.index), ~p["hot"]
    cands = {"D": (allm, "LD"), "CD": (allm, "CD"), "BCD": (allm, "BCD"),
             "D 과열제외": (cool, "LD"), "CD 과열제외": (cool, "CD"), "BCD 과열제외": (cool, "BCD"),
             "B·C 통과→D": (b & c, "LD"), "A·B·C 통과→D(깔때기)": (a & b & c, "LD")}
    rows = []
    for nm, (m, sc) in cands.items():
        for n in (20, 30, 50):
            r = run(p, top(p, m, sc, n))
            row = dict(후보=nm, 보유=n)
            for h, sl in (("설계", slice(None, SPLIT)), ("검증", slice(SPLIT + 1, None))):
                x = r.loc[sl]
                st_ = stats(x)
                e = x["net"] - ew.reindex(x.index)
                row.update({f"{h}_연환산": st_["연환산"], f"{h}_샤프": st_["샤프"], f"{h}_MDD": st_["MDD"],
                            f"{h}_EW초과": e.mean() * 12, f"{h}_EW초과_t": e.mean() / e.std() * np.sqrt(len(e))})
            rows.append(row)
    g = pd.DataFrame(rows).sort_values("설계_샤프", ascending=False)
    g["설계순위"] = range(1, len(g) + 1)
    return g


def funnel_counts(p):
    a, b, c = passes(p)
    g = pd.DataFrame({"ym": p["ym"], "유니버스": 1, "A": a, "A+B": a & b, "A+B+C": a & b & c})
    return g.groupby("ym").sum().mean().round(1)


def main():
    os.makedirs(OUT, exist_ok=True)
    p = load()
    idx = index_monthly()
    print(f"유니버스: {p['ym'].min()}~{p['ym'].max()} / 월평균 {p.groupby('ym').size().mean():.0f}종목")
    print("깔때기 단계별 월평균 종목수:")
    print(funnel_counts(p).to_string())

    q = quintiles(p)
    q.to_csv(os.path.join(OUT, "lens_quintiles.csv"), index=False, encoding="utf-8-sig")
    print("\n[1] 렌즈별 5분위 익월 수익 (비용 전, 월%)")
    show = q.copy()
    for c in ["Q1", "Q2", "Q3", "Q4", "Q5", "Q5_Q1"]:
        show[c] = (show[c] * 100).round(2)
    print(show.round(2).to_string(index=False))

    ic = ics(p)
    ic.to_csv(os.path.join(OUT, "metric_ic.csv"), index=False, encoding="utf-8-sig")
    print("\n[2] 세부 지표 순위상관 IC")
    print(ic.round(3).to_string(index=False))

    st, curves, S = strategies(p, idx)
    st.to_csv(os.path.join(OUT, "strategies.csv"), index=False, encoding="utf-8-sig")
    curves.to_csv(os.path.join(OUT, "strategy_curves.csv"), encoding="utf-8-sig")
    print("\n[3] 전략 비교 (상위 20, 비용 후)")
    cols = ["전략", "구간", "연환산", "변동성", "샤프", "MDD", "초과_연", "초과_t", "베타", "월회전율"]
    print(st[cols].round(3).to_string(index=False))
    pd.to_pickle(S, os.path.join(INTERIM, "fund_picks.pkl"))

    g = candidate_grid(p)
    g.to_csv(os.path.join(OUT, "candidate_grid.csv"), index=False, encoding="utf-8-sig")
    print("\n[4] 후보 설계 24종 — 설계구간 샤프 순 (검증구간은 고를 때 보지 않는다)")
    print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
