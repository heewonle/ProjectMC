# -*- coding: utf-8 -*-
"""종목이 바뀔 때마다 보유기간을 자동으로 잰다 — 현재 후보의 예상 추세 수명과 보유 일정.

검증(TREND_HOLDING.md)에서 나온 운용 규칙
  · 대상: 재무 점수(안정+성장+저평가) 상위 20% 이면서 200일선 위·상승 추세인 종목
  · 보유: 편입한 달부터 **6개월 고정**(12개월까지 연장해도 성과 동일) — 추세 이탈·추적손절은 더 나빴다
  · 예상 추세 수명: 진입 특성 → log(수명) 회귀(전 구간 완료 구간으로 적합).
    검증구간 순위상관 0.43 — 어느 종목 추세가 길지는 가려내지만, 이것으로 매도 시점을 정하면
    고정 6개월보다 낫지 않았다. 그래서 '정보'로만 싣는다(비중·감시 우선순위용).

    python src/holding/plan.py [--rebuild]   → results/holding/plan_YYYYMMDD.csv
"""
import os, sys, datetime as _dt
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D                                   # noqa: E402
from exits import FEATS, realized_life             # noqa: E402
import study                                       # noqa: E402

HOLD = 6


def fit_life(m):
    p = D.entries()
    p["lmcap"] = np.log(p["mcap"])
    e = p[(p["trend"] == 1) & (p["trend_prev"] == 0)].dropna(subset=FEATS).copy()
    life = realized_life(e, m)
    e["life"], e["cens"] = life[:, 0], life[:, 1].astype(bool)
    tr = e[~e["cens"]]
    mu, sd = tr[FEATS].mean(), tr[FEATS].std()
    X = np.column_stack([np.ones(len(tr)), ((tr[FEATS] - mu) / sd).clip(-4, 4).values])
    beta, *_ = np.linalg.lstsq(X, np.log(tr["life"]), rcond=None)
    return lambda d: np.exp(np.column_stack([np.ones(len(d)), ((d[FEATS] - mu) / sd).clip(-4, 4).values]) @ beta)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if "--rebuild" in sys.argv and os.path.exists(D.CACHE):
        os.remove(D.CACHE)
    m = D.mats()
    predict = fit_life(m)
    p = study.load(live=True)
    p["BCD"] = p[["LB", "LC", "LD"]].mean(axis=1)
    p["bcd_rank"] = p["BCD"].rank(pct=True)
    p["lmcap"] = np.log(p["mcap"])
    last, prev = m["TR"].index[-1], m["TR"].index[-2]
    p["gap"] = m["GAP"].loc[last].reindex(p["code"]).values
    p["trend"] = m["TR"].loc[last].reindex(p["code"]).values
    p["trend_prev"] = m["TR"].loc[prev].reindex(p["code"]).values
    c = p[(p["bcd_rank"] >= 0.8) & (p["trend"] == 1)].dropna(subset=FEATS).copy()
    c["예상추세수명_개월"] = predict(c).round(1)
    c["신규편입"] = c["trend_prev"] != 1
    asof = p["date"].max()
    c["매수기준일"] = asof.date()
    c["점검일(6개월)"] = (asof + pd.DateOffset(months=HOLD)).date()
    c["최대보유(12개월)"] = (asof + pd.DateOffset(months=12)).date()
    out = c.sort_values(["신규편입", "BCD"], ascending=[False, False])[
        ["code", "name", "sector", "BCD", "gap", "near52", "예상추세수명_개월", "신규편입",
         "매수기준일", "점검일(6개월)", "최대보유(12개월)"]]
    f = os.path.join(D.OUT, f"plan_{_dt.date.today():%Y%m%d}.csv")
    out.to_csv(f, index=False, encoding="utf-8-sig")
    print(f"기준일 {asof.date()} — 재무 상위 20% × 추세 {len(out)}종목 (신규 {int(out['신규편입'].sum())})")
    print(out.head(20).round(3).to_string(index=False))
    print(f"→ {f}")


if __name__ == "__main__":
    main()
