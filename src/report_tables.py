# -*- coding: utf-8 -*-
"""보고서 표 생성기 — results/*.csv 에서 FUNDAMENTAL / TREND_HOLDING / MIX 본문 표를 마크다운으로 찍는다.

재실행 후 보고서 수치를 손으로 옮기다 틀리지 않도록, 표는 여기서 만들고 붙인다.
    python src/report_tables.py fund|hold|mix
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")


def rd(p):
    return pd.read_csv(os.path.join(R, p))


def pct(x, d=1, sign=False):
    if pd.isna(x):
        return "—"
    s = f"{x*100:+.{d}f}" if sign else f"{x*100:.{d}f}"
    return s.replace("-", "−") + "%"


def num(x, d=2, sign=False):
    if pd.isna(x):
        return "—"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "−")


def pp(x, d=1):
    return (f"{x*100:+.{d}f}%p").replace("-", "−")


def fund():
    q = rd("fundamental/lens_quintiles.csv")
    print("## 4.1 5분위")
    for lens in q["렌즈"].unique():
        for i, (h, lab) in enumerate((("전체", "전체"), ("설계 2017-21", "설계 2017-21" if lens.startswith("A") else "설계"),
                                      ("검증 2022-26", "검증 2022-26" if lens.startswith("A") else "검증"))):
            r = q[(q["렌즈"] == lens) & (q["구간"] == h)].iloc[0]
            cells = [num(r[f"Q{k}"] * 100) for k in range(1, 6)]
            print(f"| {lens if i == 0 else ''} | {lab} | " + " | ".join(cells) + f" | {num(r['Q5_Q1']*100, sign=True)} | {num(r['t'],1)} |")
    ic = rd("fundamental/metric_ic.csv").set_index("코드")
    print("\n## 4.2 IC")
    lens = {"sector_mom": "A", "mom6_1": "A", "val_trend": "A", "neg_debt_ratio": "B", "cur_ratio": "B",
            "int_cov_r": "B", "neg_accrual": "B", "fscore": "B", "rev_g": "C", "op_g": "C", "roe": "C",
            "d_roe": "C", "ep_s": "D", "bp_s": "D", "sp_s": "D", "ebit_ev_s": "D", "cfp_s": "D"}
    for c, l in lens.items():
        r = ic.loc[c]
        print(f"| {l} | {r['지표']} | {num(r['IC'],3)} | {num(r['t'],1)} | {num(r['IC_설계'],3)} | {num(r['IC_검증'],3)} | 양수월 {r['양수월비율']:.0%}")
    s = rd("fundamental/strategies.csv")
    print("\n## 5.1 전략")
    for nm in s["전략"].unique():
        v = s[s["전략"] == nm].set_index("구간")["연환산"]
        print(f"| {nm} | {pct(v['전체'])} | {pct(v['설계 2017-21'])} | {pct(v['검증 2022-26'])} |")
    g = rd("fundamental/candidate_grid.csv").sort_values("설계순위")
    print("\n## 5.2 후보")
    for _, r in g.iterrows():
        print(f"| {int(r['설계순위'])} | {r['후보']} | {int(r['보유'])} | {pct(r['설계_연환산'])} | {num(r['설계_샤프'])} | "
              f"{pct(r['검증_연환산'])} | {num(r['검증_샤프'])} | {pp(r['검증_EW초과'])} ({num(r['검증_EW초과_t'],1)}) |")
    print("검증 EW 초과 범위", pp(g["검증_EW초과"].min()), pp(g["검증_EW초과"].max()), "양수", (g["검증_EW초과"] > 0).sum())
    ro = rd("fundamental/risk_overlays_BCD_50.csv")
    print("\n## 6.1 리스크")
    for nm in ro["구성"].unique():
        x = ro[ro["구성"] == nm].set_index("구간")
        a, d, t = x.loc["전체"], x.loc["설계 2017-21"], x.loc["검증 2022-26"]
        print(f"| {nm} | {pct(a['연환산'])} | {num(a['샤프'])} | {pct(a['MDD'])} | {num(d['샤프'])} | {num(t['샤프'])} | {pct(t['MDD'])} |")
    op = rd("fundamental/ops_spec.csv")
    print("\n## 6.2 운용")
    for (n, c, reg), x in op.groupby(["N", "주기", "국면"]):
        x = x.set_index("구간")
        print(f"| {n} | {c} | {'있음' if reg else '없음'} | {pct(x.loc['전체','연'])} | {num(x.loc['전체','샤프'])} | {pct(x.loc['전체','MDD'])} | "
              f"{pct(x.loc['설계','연'])} / {num(x.loc['설계','샤프'])} / {pct(x.loc['설계','MDD'],0)} | {pct(x.loc['검증','연'])} / {num(x.loc['검증','샤프'])} / {pct(x.loc['검증','MDD'],0)} |")
    rt = rd("fundamental/robust_tests.csv")
    print("\n## 6.3 강건성")
    for _, r in rt.iterrows():
        print(f"| {r['시험']} | {pct(r['연환산'])} | {num(r['샤프'])} | {pp(r['EW초과_연'])} ({num(r['EW초과_t'],1)}) | 회전 {r['월회전율']:.0%}")
    y = rd("fundamental/robust_yearly.csv").set_index("ym")
    print("\n## 연도별")
    for c in ("모델", "유니버스EW", "KOSPI"):
        print(f"| {c} | " + " | ".join(pct(v) for v in y[c]) + " |")
    print("모델>EW 연도", int((y["모델-EW"] > 0).sum()), "/", len(y))
    bs = rd("fundamental/robust_bootstrap.csv")
    print("\n## 부트스트랩"); print(bs.to_string())
    print(rd("fundamental/robust_dsr.csv").round(3).to_string())
    st = rd("fundamental/strategies.csv")
    x = st[(st["전략"] == "유니버스 동일가중")].set_index("구간")
    print("\nEW 전체 연/샤프/MDD", pct(x.loc["전체", "연환산"]), num(x.loc["전체", "샤프"]), pct(x.loc["전체", "MDD"]))
    print("월회전율 기본/분기", rt.set_index("시험")["월회전율"].round(3).to_dict())


def hold():
    e = rd("holding/event_horizon.csv")
    print("## 2.1 사건연구 (유니버스초과 %)")
    for s in ["재무 BCD 상위 20% + 추세", "재무 BCD 상위 50", "12-1 모멘텀 상위 10%", "200일선 위·상승(상태)", "새 추세 시작(200일선 돌파)"]:
        for i, h in enumerate(("설계 2017-21", "검증 2022-26")):
            x = e[(e["신호"] == s) & (e["구간"] == h)].set_index("보유개월")["유니버스초과"]
            print(f"| {s if i == 0 else ''} | {h if i == 0 else h[:2]} | " + " | ".join(num(x[k] * 100, 1) for k in (1, 3, 6, 9, 12, 18, 24, 36)) + " |")
    x = e[(e["신호"] == "재무 BCD 상위 20% + 추세") & (e["구간"] == "전체")].set_index("보유개월")["유니버스초과_t"]
    print("t 전체", x.round(1).to_dict())
    j = rd("holding/jt_horizon.csv")
    print("\n## 2.2 겹침")
    x = j[j["신호"] == "재무 BCD 상위 20% + 추세"]
    for h in (1, 3, 6, 9, 12, 24):
        y = x[x["보유개월"] == h].set_index("구간")
        print(f"| {h}개월 | {pct(y.loc['전체','연환산'])} | {pct(y.loc['설계 2017-21','연환산'])} | {pct(y.loc['검증 2022-26','연환산'])} | {num(y.loc['전체','샤프'])} | {pct(y.loc['전체','MDD'],0)} | {y.loc['전체','월회전율']:.0%} |")
    u = j[(j["신호"] == "유니버스 전체") & (j["보유개월"] == 6)].set_index("구간")["연환산"]
    print("유니버스 6M", u.round(3).to_dict())
    print("코스피 대비 초과")
    for s, lab in (("재무 BCD 상위 20% + 추세", "재무+추세"), ("유니버스 전체", "종목군")):
        for h in ("설계 2017-21", "검증 2022-26"):
            y = j[(j["신호"] == s) & (j["구간"] == h)].set_index("보유개월")["초과_연"]
            print(lab, h, " | ".join(num(y[k] * 100, 1, True) for k in (1, 3, 6, 12, 24)))
    jl = rd("holding/large/jt_horizon.csv")
    print("대형주 유니버스 전체 초과", jl[(jl["신호"] == "유니버스 전체") & (jl["구간"] == "전체")].set_index("보유개월")["초과_연"].round(3).to_dict())
    tl = rd("holding/trend_life.csv"); print("\n## 3 수명"); print(tl.round(3).to_string())
    sv = rd("holding/trend_survival.csv"); print(sv.head(12).round(3).to_string())
    a = rd("holding/trend_age_returns.csv")
    print("\n## 나이별")
    for h in ("전체", "설계 2017-21", "검증 2022-26"):
        v = a[a["구간"] == h].pivot(index="종목군", columns="추세나이", values="유니버스초과_월") * 100
        t = a[a["구간"] == h].pivot(index="종목군", columns="추세나이", values="t")
        cols = ["1", "2", "3", "4-6", "7-12", "13-24", "25+"]
        print(h); print(v[cols].round(2).to_string()); print(t[cols].round(1).to_string())
    print("\n## 4.1 예측")
    print(rd("holding/life_predict_fit.csv").round(3).to_string())
    print(rd("holding/life_predict_quintiles.csv").round(2).to_string())
    print(rd("holding/life_predict_coef.csv").round(3).to_string())
    ex = rd("holding/exit_rules.csv")
    print("\n## 4.2 청산")
    for en in ex["진입"].unique():
        print("진입", en)
        x = ex[ex["진입"] == en]
        for rn in x["청산"].unique():
            y = x[x["청산"] == rn].set_index("구간")
            print(f"| {rn} | {y.loc['전체','평균보유월']:.1f} | {pct(y.loc['전체','연환산'])} | {pp(y.loc['설계 2017-21','유니버스초과_연'])} | {pp(y.loc['검증 2022-26','유니버스초과_연'])} | {num(y.loc['전체','샤프'])} | {pct(y.loc['전체','MDD'],0)} |")


def mix():
    import importlib
    sys.path.insert(0, os.path.join(ROOT, "src", "mix"))
    from streams import load
    from mix import mix as mixf, metrics
    d = load()
    print("## 스트림 연환산")
    for h, sl in (("전체", slice(None)), ("설계", slice(None, "2021-12")), ("검증", slice("2022-01", None))):
        print(h, d.loc[sl].apply(lambda x: (1 + x).prod() ** (12 / len(x)) - 1).round(3).to_dict())
    print(d.corr().round(2)[["KOSPI", "KOSPI200 TR"]].to_string())
    for suf, strat, idx in (("_tr", "재무모델 TR", "KOSPI200 TR"), ("", "재무모델", "KOSPI")):
        g = rd(f"mix/mix_fixed{suf}.csv")
        m = g[(g["전략"] == strat) & (g["재조정"] == "M")]
        print(f"\n## 샤프 by 비중 {strat}")
        for h in ("설계 2017-21", "검증 2022-26", "전체"):
            print(h, " | ".join(num(v) for v in m[m["구간"] == h].sort_values("지수비중")["샤프"]))
        print("MDD 전체", " | ".join(pct(v, 0) for v in m[m["구간"] == "전체"].sort_values("지수비중")["MDD"]))
        for s2 in g["전략"].unique():
            mm = g[(g["전략"] == s2) & (g["재조정"] == "M")]
            des = mm[mm["구간"] == "설계 2017-21"].set_index("지수비중")["샤프"]
            tes = mm[mm["구간"] == "검증 2022-26"].set_index("지수비중")["샤프"]
            w = pd.concat([des, tes], axis=1).min(axis=1).idxmax()
            print(f"  {s2}: 최소최대 {w} ({des[w]:.2f}/{tes[w]:.2f}), 60% ({des[0.6]:.2f}/{tes[0.6]:.2f}), 50% ({des[0.5]:.2f}/{tes[0.5]:.2f}) 설계최적 {des.idxmax()} 검증샤프 {tes[des.idxmax()]:.2f}")
        print("구성표 (띠 재조정)")
        for s2, ws in ((strat, (0.0, 0.5, 0.6)), (s2 := (strat.replace("재무모델", "재무+추세6M")), (0.5, 0.6))):
            for w in ws:
                r = mixf(d[s2], d[idx], w, "B")
                for h, sl in (("전체", slice(None)), ("설계", slice(None, "2021-12")), ("검증", slice("2022-01", None))):
                    mt = metrics(r.loc[sl], d[idx].loc[sl])
                    print(f"  {s2} 지수{int(w*100)}% {h}: 연 {pct(mt['연환산'])} 샤프 {num(mt['샤프'])} MDD {pct(mt['MDD'],0)} 지수대비 {pp(mt['코스피초과_연'])} TE {pct(mt['추적오차'])} 36M승률 {mt.get('36M창_코스피승률',np.nan):.3f} 최악36M {pct(mt.get('최악36M_상대',np.nan),0)}")
        r = mixf(d[idx], d[idx], 1.0, "B")
        for h, sl in (("전체", slice(None)), ("설계", slice(None, "2021-12")), ("검증", slice("2022-01", None))):
            mt = metrics(d[idx].loc[sl], d[idx].loc[sl])
            print(f"  {idx} {h}: 연 {pct(mt['연환산'])} 샤프 {num(mt['샤프'])} MDD {pct(mt['MDD'],0)}")
        dy = rd(f"mix/mix_dynamic{suf}.csv")
        print("동적")
        print(dy.pivot_table(index=["전략", "규칙"], columns="구간", values=["샤프", "연환산"]).round(3).to_string())
        print("재조정 주기 (지수 50%, 전체)")
        print(g[(g["전략"] == strat) & (g["지수비중"] == 0.5) & (g["구간"] == "전체")].set_index("재조정")[["연환산", "샤프", "MDD"]].round(3).to_string())
        f60 = g[(g["재조정"] == "M") & (g["지수비중"] == 0.6)]
        print("고정60 월재조정 샤프", f60.pivot(index="전략", columns="구간", values="샤프").round(3).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"fund": fund, "hold": hold, "mix": mix}[sys.argv[1]]()
