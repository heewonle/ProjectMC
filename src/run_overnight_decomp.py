# -*- coding: utf-8 -*-
"""오버나이트 프리미엄의 원인 분해 (2015~2026).

본 연구에서 유일하게 살아남았던 현상이 '전일 종가 → 익일 시가' 양(+)의 수익이다.
run_overnight.py에서 그 상당 부분이 **상한가 마감 종목**에서 나오고,
그 종목들은 애초에 종가 동시호가에 매수할 수 없다는 것이 드러났다.

여기서는 프리미엄을 요인별로 쪼개, 체결 가능한 영역에 무엇이 남는지 본다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from run_overnight import build
from run_regime import load_clean


def tstat(s):
    return s.mean() / s.std() * np.sqrt(len(s)) if len(s) > 1 and s.std() > 0 else np.nan


def table(c, by, label, fill_only=False):
    x = c[~c["limit_up_close"]] if fill_only else c
    g = x.groupby(by)["gross"]
    r = pd.DataFrame({"건수": g.size(), "평균": g.mean(), "중앙": g.median()})
    r["t값"] = [tstat(v) for _, v in x.groupby(by)["gross"]]
    r["기여도"] = r["건수"] / r["건수"].sum() * r["평균"]
    r.index.name = label
    return r


def main():
    d = load_clean()
    c = build(d)
    c["당일등락"] = c["close"] / c["p_close"] - 1
    c["요일"] = c["date"].dt.dayofweek.map(
        {0: "월", 1: "화", 2: "수", 3: "목", 4: "금"})
    c["등락구간"] = pd.cut(c["당일등락"],
                          [-1, -0.10, -0.03, 0.03, 0.10, 0.20, 0.29, 1],
                          labels=["-10%↓", "-10~-3%", "-3~+3%", "+3~10%",
                                  "+10~20%", "+20~29%", "상한가권"])
    c["RVOL구간"] = pd.qcut(c["rvol"], 5, labels=["Q1(낮음)", "Q2", "Q3", "Q4", "Q5(높음)"])
    c["가격대"] = pd.cut(c["close"], [0, 2000, 5000, 20000, 50000, 1e9],
                        labels=["~2천", "2~5천", "5천~2만", "2~5만", "5만↑"])

    pd.set_option("display.width", 220, "display.unicode.east_asian_width", True)
    fmt = lambda v: f"{v:+.4f}"
    out = {}

    print("=" * 76)
    print("■ C1. 당일 등락률 구간별 — 익일 오버나이트 수익률 (비용 前)")
    print("=" * 76)
    t = table(c, "등락구간", "당일등락")
    print(t.to_string(float_format=fmt))
    print("  → 프리미엄은 '많이 오른 종목'에 집중된다. 상한가권이 압도적이다.")
    out["등락구간"] = t

    print()
    print("=" * 76)
    print("■ C2. 같은 표 — 상한가 마감 종목 제외 (실제 매수 가능한 것만)")
    print("=" * 76)
    t2 = table(c, "등락구간", "당일등락", fill_only=True)
    print(t2.to_string(float_format=fmt))
    print("  → 상한가를 빼면 +20~29% 구간의 평균이 급감한다. 프리미엄의 원천이 그쪽이었다.")
    out["등락구간_체결가능"] = t2

    print()
    print("=" * 76)
    print("■ C3. RVOL 5분위별 (체결 가능 종목만)")
    print("=" * 76)
    t3 = table(c, "RVOL구간", "RVOL", fill_only=True)
    print(t3.to_string(float_format=fmt))
    out["RVOL"] = t3

    print()
    print("=" * 76)
    print("■ C4. 가격대별 (체결 가능 종목만) — 저가주 효과 점검")
    print("=" * 76)
    t4 = table(c, "가격대", "주가", fill_only=True)
    print(t4.to_string(float_format=fmt))
    print("  → 호가단위/주가 비율이 큰 저가주일수록 '시가 반올림'만으로도 수익이 부풀 수 있다.")
    out["가격대"] = t4

    print()
    print("=" * 76)
    print("■ C5. 요일별 (체결 가능 종목만)")
    print("=" * 76)
    t5 = table(c, "요일", "요일", fill_only=True).reindex(["월", "화", "수", "목", "금"])
    print(t5.to_string(float_format=fmt))
    out["요일"] = t5

    print()
    print("=" * 76)
    print("■ C6. 프리미엄의 출처 분해 — 전체 평균을 무엇이 만드는가")
    print("=" * 76)
    tot = c["gross"].mean()
    lu = c[c["limit_up_close"]]
    rest = c[~c["limit_up_close"]]
    share_lu = len(lu) / len(c) * lu["gross"].mean()
    print(f"  전체 평균 오버나이트                : {tot:+.4%}  (n={len(c):,})")
    print(f"    ├ 상한가 마감분 기여 (매수 불가)  : {share_lu:+.4%}  "
          f"({len(lu)/len(c):.2%} × {lu['gross'].mean():+.3%})")
    print(f"    └ 나머지 기여 (매수 가능)         : {tot-share_lu:+.4%}  "
          f"({len(rest)/len(c):.2%} × {rest['gross'].mean():+.3%})")
    print(f"  → 전체 프리미엄의 {share_lu/tot:.1%}가 체결 불가능한 구간에서 나온다.")

    with pd.ExcelWriter(os.path.join(RESULTS, "overnight_decomp.xlsx")) as w:
        for k, v in out.items():
            v.to_excel(w, sheet_name=k[:28])
    for k, v in out.items():
        v.to_csv(os.path.join(RESULTS, f"decomp_{k}.csv"), encoding="utf-8-sig")
    return out


if __name__ == "__main__":
    main()
