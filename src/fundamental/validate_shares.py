# -*- coding: utf-8 -*-
"""주식수 소급계수 C 검증 — 정답지는 네이버 '비수정' 종가.

네이버 m.stock trend API 에 bizdate 커서를 주면 **그 시점의 실제 종가**가 온다
(삼성전자 2018-04-19 = 2,639,000원; 일봉 siseJson 은 52,780 으로 수정돼 있다).
그래서  C_true(날짜) = 비수정 종가 / 수정 종가  가 정확한 소급계수다.

표본 회사 × 5개 시점에서 C_true 와 EPS 기반 C 를 비교한다.
  · 일치율(로그 차 < 0.1)이 높으면 EPS 방식으로 충분하다.
  · 어긋난 회사는 시가총액이 k배 틀린다 → 밸류 팩터를 오염시킨다.
산출: results/fundamental/validate_shares.csv
"""
import os, sys, json, random, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import get, INTERIM, RESULTS, RAW_D

OUT = os.path.join(RESULTS, "fundamental")
DATES = ["2017-06-30", "2019-06-28", "2021-06-30", "2023-06-30", "2025-06-30"]


def actual_close(code, date):
    nxt = (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime("%Y%m%d")
    r = get(f"https://m.stock.naver.com/api/stock/{code}/trend",
            params={"pageSize": 1, "bizdate": nxt},
            headers={"Referer": "https://m.stock.naver.com/"})
    j = r.json()
    if not j:
        return None
    x = j[0]
    return x["bizdate"], float(x["closePrice"].replace(",", ""))


def main(n=400, seed=7):
    os.makedirs(OUT, exist_ok=True)
    w = pd.read_parquet(os.path.join(INTERIM, "fund_q.parquet"))
    d = pd.concat([pd.read_parquet(os.path.join(RAW_D, f)) for f in
                   ("daily_long.parquet", "delisted_full.parquet")])
    d = d[d["close"] > 0].drop_duplicates(["code", "date"])
    codes = sorted(set(w["code"]) & set(d["code"]))
    random.Random(seed).shuffle(codes)
    # 사건이 있는 회사를 절반 섞어 검정력을 높인다
    ev = set(w.loc[w["n_events"] > 0, "code"])
    pick = [c for c in codes if c in ev][: n // 2] + [c for c in codes if c not in ev][: n // 2]
    jobs = [(c, dt) for c in pick for dt in DATES]

    def one(job):
        c, dt = job
        try:
            return (c, dt) + (actual_close(c, dt) or (None, None))
        except Exception:
            return (c, dt, None, None)

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, jobs))
    r = pd.DataFrame(res, columns=["code", "date", "bizdate", "actual"]).dropna()
    r["bizdate"] = pd.to_datetime(r["bizdate"])
    r = r.merge(d[["code", "date", "close"]].rename(columns={"date": "bizdate"}),
                on=["code", "bizdate"], how="inner")
    r["C_true"] = r["actual"] / r["close"]
    # 그 날짜가 속한 분기의 C
    q = r["bizdate"].dt.year * 4 + (r["bizdate"].dt.quarter - 1)
    r["t"] = q
    r = r.merge(w[["code", "t", "C", "n_events"]], on=["code", "t"], how="left")
    r["C"] = r["C"].fillna(1.0)
    r["err"] = np.log(r["C"] / r["C_true"])
    r["ok"] = r["err"].abs() < 0.1
    r["split_true"] = np.log(r["C_true"]).abs() >= 0.1
    r.to_csv(os.path.join(OUT, "validate_shares.csv"), index=False, encoding="utf-8-sig")
    print(f"관측 {len(r)} (회사 {r['code'].nunique()})")
    print(f"  전체 일치율 {r['ok'].mean():.3f}")
    print(f"  실제 소급계수≠1 인 관측 {r['split_true'].sum()} 중 일치 {r.loc[r['split_true'], 'ok'].mean():.3f}")
    print(f"  실제 소급계수=1 인 관측 {(~r['split_true']).sum()} 중 일치 {r.loc[~r['split_true'], 'ok'].mean():.3f}")
    print(f"  C=1 로 두었다면(보정 안 함) 일치율 {(np.log(r['C_true']).abs() < 0.1).mean():.3f}")
    bad = r[~r["ok"]].sort_values("err")
    print(bad[["code", "bizdate", "actual", "close", "C_true", "C", "n_events"]].head(25).to_string())


if __name__ == "__main__":
    main()
