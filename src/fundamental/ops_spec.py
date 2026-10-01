# -*- coding: utf-8 -*-
"""운용 규칙 확정 (FUNDAMENTAL.md §6.2) — 보유 20/50 × 명단 월/분기 × 국면 관리 유무, 일별 시뮬.

산출: results/fundamental/ops_spec.csv
"""
import os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import study, risk, robustness as rb     # noqa: E402


def main():
    p = study.load()
    sectors = p.set_index(["ym", "code"])["sector"].to_dict()
    px, cal = risk.daily_matrix()
    k = risk.kospi_daily(cal)
    first = pd.Series(cal, index=cal).groupby(cal.to_period("M")).max()[p["ym"].min()]
    last = cal[cal <= pd.Timestamp("2026-08-31")][-1]
    rows = []
    for n in (20, 50):
        study.N_HOLD_RISK = n
        for q in (None, {4, 5, 8, 11}):
            pk = rb.model_picks(p, n, months=q)
            for reg in (False, True):
                nav = risk.simulate(pk, sectors, px, cal, k, regime=reg, start=first, end=last)
                for h, (a, b) in (("전체", (None, None)), ("설계", (None, "2021-12-31")), ("검증", ("2021-12-30", None))):
                    x = nav.loc[a:b]
                    s = risk.dstats(x / x.iloc[0])
                    rows.append(dict(N=n, 주기="분기" if q else "월", 국면=reg, 구간=h,
                                     연=s["연환산"], 샤프=s["샤프"], MDD=s["MDD"]))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(study.OUT, "ops_spec.csv"), index=False, encoding="utf-8-sig")
    print(d.pivot_table(index=["N", "주기", "국면"], columns="구간", values=["연", "샤프", "MDD"]).round(3).to_string())


if __name__ == "__main__":
    main()
