# -*- coding: utf-8 -*-
"""남은 시가총액 결측(유동 종목-월 2.1%)의 영향 — 채워 넣었을 때와 극단 가정에서 결론이 흔들리나.

채우기 (민감도 — 주식수에 사후정보가 약간 섞인다)
  1순위: 같은 회사의 **다음** 유효 주식수 추정치(bfill)  — 분할계수 C 로 이미 수정 단위
  2순위: 네이버 현재 상장주식수 (현재 상장사만; 현재 = 수정 단위)
  둘 다 없으면 여전히 결측(상장폐지 + 끝까지 EPS 를 못 구한 회사)

극단 가정 (상·하한)
  채운 종목의 저평가 지표를 모두 '가장 싸다'(최상위) / '가장 비싸다'(최하위)로 둔다.
  결측 종목이 모델에 들어오는 최대·최소 경우 — 이 범위 안에서 결론이 바뀌지 않으면 결측은 무해.

비교: 유니버스 크기, 렌즈 5분위, 최종 모델(BCD 상위 50, 월 재조정) 대 유니버스,
      결측이던 종목의 특성(점수·다음 달 수익)과 모델 편입 비중.
산출: results/recheck_missing.csv
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "src", "fundamental")):
    sys.path.insert(0, p)
from common import INTERIM, RESULTS          # noqa: E402
import study, panel as P, robustness as rb   # noqa: E402

VALUE = ["ep", "bp", "sp", "cfp", "ebit_ev"]


def raw_panel():
    return pd.read_parquet(os.path.join(INTERIM, "fund_panel.parquet"))


def impute(df):
    df = df.sort_values(["code", "ym"]).copy()
    miss = df["mcap"].isna() & df["px"].notna()
    df["was_missing"] = miss
    sh = df.groupby("code")["shares_q"].bfill()
    df["imp_src"] = np.where(miss & sh.notna(), "다음 보고서", "")
    df.loc[miss, "shares_q"] = sh[miss]
    try:
        from validate_mcap import naver_mcap
        nv = naver_mcap()
        nv["sh_now"] = nv["nv_mcap"] / nv["nv_close"]
        now = df["code"].map(nv.set_index("code")["sh_now"])
        still = miss & df["shares_q"].isna() & now.notna()
        df.loc[still, "shares_q"] = now[still]
        df.loc[still, "imp_src"] = "네이버 현재"
    except Exception as e:
        print("  네이버 현재 주식수 실패:", e)
    df.loc[miss, "mcap"] = df.loc[miss, "px"] * df.loc[miss, "shares_q"]
    P.value_ratios(df)
    return df


def extreme(df, side):
    """채운 행의 밸류 지표를 그 달 최상/최하로."""
    df = df.copy()
    m = df["was_missing"] & df["mcap"].notna()
    for c in VALUE:
        mx = df.groupby("ym")[c].transform("max")
        mn = df.groupby("ym")[c].transform("min")
        df.loc[m, c] = (mx if side == "cheap" else mn)[m]
    return df


def evaluate(df, label, rows, flag=None):
    p = study.load(panel=df)
    ew = study.run(p, rb.ew_picks(p))
    m = study.run(p, rb.model_picks(p))
    q = study.quintiles(p)
    out = dict(경우=label, 월평균종목수=p.groupby("ym").size().mean())
    for h, sl in (("전체", slice(None)), ("설계", slice(None, study.SPLIT)), ("검증", slice(study.SPLIT + 1, None))):
        x, e = m["net"].loc[sl], (m["net"] - ew["net"]).loc[sl]
        out[f"모델연_{h}"] = (1 + x).prod() ** (12 / len(x)) - 1
        out[f"유니버스초과_{h}"] = e.mean() * 12
        out[f"초과t_{h}"] = e.mean() / e.std() * np.sqrt(len(e))
    for _, r in q[q["구간"] == "전체"].iterrows():
        out[f"5분위차_{r['렌즈'][0]}"] = r["Q5_Q1"]
        out[f"5분위t_{r['렌즈'][0]}"] = r["t"]
    if "was_missing" in p:
        picks = rb.model_picks(p)
        key = set((ym, c) for ym, cs in picks.items() for c in cs)
        wm = p.set_index(["ym", "code"])["was_missing"]
        out["모델 편입 중 결측이던 비율"] = np.mean([bool(wm.get(k, False)) for k in key])
        out["유니버스 중 결측이던 비율"] = p["was_missing"].mean()
    rows.append(out)
    return p


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    raw = raw_panel()
    rows = []
    liq = raw[(raw["ym"] >= study.START) & (raw["ym"] <= study.END) & (raw["val20_k"] >= 5e8)]
    print(f"유동 종목-월 중 시총 결측 {liq['mcap'].isna().mean():.2%} ({liq['mcap'].isna().sum():,}건, {liq.loc[liq['mcap'].isna(),'code'].nunique()}종목)")

    evaluate(raw, "현재(결측 제외)", rows)
    imp = impute(raw)
    li = imp[(imp["ym"] >= study.START) & (imp["ym"] <= study.END) & (imp["val20_k"] >= 5e8)]
    print("채운 출처:", li.loc[li["was_missing"], "imp_src"].replace("", "못 채움").value_counts().to_dict())
    p = evaluate(imp, "채움(다음 보고서·네이버 현재)", rows)
    evaluate(extreme(imp, "cheap"), "극단: 결측 종목 = 가장 쌈", rows)
    evaluate(extreme(imp, "dear"), "극단: 결측 종목 = 가장 비쌈", rows)

    # 결측이던 종목의 특성 (채운 패널, 유니버스 안)
    p = p.assign(BCD=p[["LB", "LC", "LD"]].mean(axis=1))
    p["uni"] = p.groupby("ym")["fwd"].transform("mean")
    g = p.groupby("was_missing")
    prof = pd.DataFrame({
        "종목-월": g.size(),
        "B 안정성 백분위": g["LB"].mean(), "C 성장성 백분위": g["LC"].mean(),
        "D 저평가 백분위": g["LD"].mean(), "BCD 합산": g["BCD"].mean(),
        "적자 비율": g["ni_own_ttm"].apply(lambda s: (s <= 0).mean()),
        "다음달 유니버스 대비(월%)": g.apply(lambda t: (t["fwd"] - t["uni"]).mean() * 100),
        "시총 중앙(억)": g["mcap"].median() / 1e8,
    }).T
    prof.columns = ["원래 있던 종목" if not c else "결측이던 종목" for c in prof.columns]
    print("\n[결측이던 종목은 어떤 회사인가] (채운 패널의 유니버스 안)")
    print(prof.round(3).to_string())

    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RESULTS, "recheck_missing.csv"), index=False, encoding="utf-8-sig")
    prof.to_csv(os.path.join(RESULTS, "recheck_missing_profile.csv"), encoding="utf-8-sig")
    show = t.set_index("경우").T
    print("\n[결론 비교]")
    print(show.round(4).to_string())


if __name__ == "__main__":
    main()
