# -*- coding: utf-8 -*-
"""시가총액 검증 — 패널의 최신 시가총액 vs 네이버 현재 시가총액(정답).

패널 시가총액 = 수정주가 × (NI/EPS 주식수 × C_true). 주식수 추정이 틀리면
E/P·B/P 가 그대로 틀린다. 최신 월말은 C=1 이라 '주식수 수준'을 검정한다.
(분할 소급계수 C 자체는 실제 종가로 쟀으므로 분기말에서는 정의상 맞다.)

산출: results/fundamental/validate_mcap.csv
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import get, INTERIM, RESULTS

OUT = os.path.join(RESULTS, "fundamental")


def naver_mcap():
    rows = []
    for mk in ("KOSPI", "KOSDAQ"):
        for page in range(1, 40):
            j = get(f"https://m.stock.naver.com/api/stocks/marketValue/{mk}",
                    params={"page": page, "pageSize": 100},
                    headers={"Referer": "https://m.stock.naver.com/"}).json()
            st = j.get("stocks") or []
            if not st:
                break
            for s in st:
                rows.append((s["itemCode"], s["stockName"], float(s["marketValue"].replace(",", "")) * 1e8,
                             float(s["closePrice"].replace(",", ""))))
    return pd.DataFrame(rows, columns=["code", "nv_name", "nv_mcap", "nv_close"])


def main():
    os.makedirs(OUT, exist_ok=True)
    p = pd.read_parquet(os.path.join(INTERIM, "fund_panel.parquet"))
    last = p[p["ym"] == p["ym"].max()]
    nv = naver_mcap()
    r = last.merge(nv, on="code")
    # 같은 날 종가 기준으로 맞춘다
    r["mcap_same"] = r["shares_q"] * r["nv_close"]
    r["err"] = np.log(r["mcap_same"] / r["nv_mcap"])
    r["abs_err"] = r["err"].abs()
    print(f"비교 {len(r)}종목 (패널 {last['ym'].iloc[0]})")
    for th in (0.05, 0.1, 0.2, 0.5):
        print(f"  |log 오차| < {th}: {(r['abs_err'] < th).mean():.3f}")
    print(f"  중앙값 오차 {r['err'].median():+.3f}")
    print("  큰 오차:")
    print(r.sort_values("abs_err", ascending=False)[["code", "name", "nv_mcap", "mcap_same", "err",
                                                     "C_src"]].head(20).to_string())
    r[["code", "name", "nv_mcap", "mcap_same", "err", "C_src"]].to_csv(
        os.path.join(OUT, "validate_mcap.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
