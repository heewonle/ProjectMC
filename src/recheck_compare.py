# -*- coding: utf-8 -*-
"""주식수 결측 수정 전/후 핵심 결론 대조 — results/recheck_shares.csv

    python src/recheck_compare.py <이전 결과 폴더>   (fundamental/ holding/ mix/ 를 담은 폴더)
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEW = os.path.join(ROOT, "results")


def rd(base, path):
    return pd.read_csv(os.path.join(base, path))


def facts(B):
    f = []

    def add(study, item, val):
        f.append((study, item, val))

    q = rd(B, "fundamental/lens_quintiles.csv")
    for _, r in q.iterrows():
        add("재무", f"5분위 Q5-Q1 {r['렌즈']} {r['구간']} (월%)", r["Q5_Q1"] * 100)
        add("재무", f"5분위 t {r['렌즈']} {r['구간']}", r["t"])
    ic = rd(B, "fundamental/metric_ic.csv")
    for _, r in ic.iterrows():
        add("재무", f"IC t {r['지표']}", r["t"])
    s = rd(B, "fundamental/strategies.csv")
    for _, r in s.iterrows():
        add("재무", f"상위20 {r['전략']} {r['구간']} 연환산%", r["연환산"] * 100)
    g = rd(B, "fundamental/candidate_grid.csv")
    top = g.sort_values("설계_샤프", ascending=False).iloc[0]
    add("재무", "후보24 설계 1위", f"{top['후보']} {int(top['보유'])}")
    add("재무", "후보24 중 검증구간 유니버스 초과>0 개수", int((g["검증_EW초과"] > 0).sum()))
    add("재무", "후보24 설계샤프-검증샤프 순위상관", g["설계_샤프"].rank().corr(g["검증_샤프"].rank()))
    ro = rd(B, "fundamental/risk_overlays_BCD_50.csv")
    for _, r in ro[ro["구간"] == "전체"].iterrows():
        add("재무", f"리스크 {r['구성']} 연%/샤프/MDD%", f"{r['연환산']*100:.1f} / {r['샤프']:.2f} / {r['MDD']*100:.1f}")
    rt = rd(B, "fundamental/robust_tests.csv")
    for _, r in rt.iterrows():
        add("재무", f"강건성 {r['시험']} 유니버스초과%p (t)", f"{r['EW초과_연']*100:+.1f} ({r['EW초과_t']:.2f})")
    bs = rd(B, "fundamental/robust_bootstrap.csv")
    for _, r in bs.iterrows():
        add("재무", f"부트스트랩 P(유니버스 초과>0) {r['구간']}", r["P_EW초과양수"])
    add("재무", "Deflated Sharpe", rd(B, "fundamental/robust_dsr.csv")["DSR"].iloc[0])
    y = rd(B, "fundamental/robust_yearly.csv")
    add("재무", "유니버스 이긴 연도 수 / 전체", f"{int((y['모델-EW'] > 0).sum())} / {len(y)}")
    op = rd(B, "fundamental/ops_spec.csv")
    for _, r in op[(op["N"] == 50) & (op["주기"] == "분기") & (op["국면"])].iterrows():
        add("재무", f"운용규칙 N50·분기·국면 {r['구간']} 연%/샤프/MDD%", f"{r['연']*100:.1f} / {r['샤프']:.2f} / {r['MDD']*100:.1f}")

    e = rd(B, "holding/event_horizon.csv")
    x = e[e["신호"] == "재무 BCD 상위 20% + 추세"]
    for _, r in x[x["보유개월"].isin([3, 6, 12, 18, 36])].iterrows():
        add("보유기간", f"재무+추세 유니버스초과 {r['구간']} {int(r['보유개월'])}개월 %", r["유니버스초과"] * 100)
    j = rd(B, "holding/jt_horizon.csv")
    x = j[(j["신호"] == "재무 BCD 상위 20% + 추세") & (j["구간"] == "전체")]
    best = x.loc[x["연환산"].idxmax()]
    add("보유기간", "재무+추세 겹침 포트 최적 보유(개월)", int(best["보유개월"]))
    for h in (1, 6, 12, 24):
        add("보유기간", f"재무+추세 겹침 {h}개월 연환산%", x.set_index("보유개월").loc[h, "연환산"] * 100)
    tl = rd(B, "holding/trend_life.csv")
    add("보유기간", "추세 중앙 수명(전체)", tl.set_index("구분").loc["전체", "중앙수명"])
    ex = rd(B, "holding/exit_rules.csv")
    x = ex[(ex["진입"] == "재무 상위 20% + 추세(신규 편입)") & (ex["구간"] == "검증 2022-26")]
    x = x.set_index("청산")["유니버스초과_연"] * 100
    add("보유기간", "청산 규칙 검증구간 1위", x.idxmax())
    for k in ("고정 6개월", "고정 12개월", "추세 이탈", "추적손절 -20%", "예측 수명만큼"):
        add("보유기간", f"청산 {k} 검증 유니버스초과%p", x.get(k, np.nan))
    lp = rd(B, "holding/life_predict_fit.csv")
    add("보유기간", "수명 예측 검증 순위상관", lp["검증_순위상관"].iloc[0])

    for suf, lab in (("", "가격"), ("_tr", "배당포함")):
        p = os.path.join(B, f"mix/mix_fixed{suf}.csv")
        if not os.path.exists(p):
            continue
        g = pd.read_csv(p)
        for strat in g["전략"].unique()[:2]:
            m = g[(g["전략"] == strat) & (g["재조정"] == "M")]
            des = m[m["구간"] == "설계 2017-21"].set_index("지수비중")["샤프"]
            tes = m[m["구간"] == "검증 2022-26"].set_index("지수비중")["샤프"]
            add("지수혼합", f"[{lab}] {strat} 최소최대 지수비중", pd.concat([des, tes], axis=1).min(axis=1).idxmax())
            add("지수혼합", f"[{lab}] {strat} 설계 최적 지수비중", des.idxmax())
            b = g[(g["전략"] == strat) & (g["재조정"] == "B") & (g["구간"] == "전체")].set_index("지수비중")
            for w in (0.0, 0.6):
                add("지수혼합", f"[{lab}] {strat} 지수{int(w*100)}% 연%/샤프/MDD%",
                    f"{b.loc[w,'연환산']*100:.1f} / {b.loc[w,'샤프']:.2f} / {b.loc[w,'MDD']*100:.1f}")
    return pd.DataFrame(f, columns=["연구", "항목", "값"])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    old = facts(sys.argv[1]).rename(columns={"값": "수정 전"})
    new = facts(NEW).rename(columns={"값": "수정 후"})
    d = old.merge(new, on=["연구", "항목"], how="outer")

    def fmt(v):
        return f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)

    d["수정 전"] = d["수정 전"].map(fmt)
    d["수정 후"] = d["수정 후"].map(fmt)
    d.to_csv(os.path.join(NEW, "recheck_shares.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 70)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
