# -*- coding: utf-8 -*-
"""KOSPI/KOSDAQ 전 종목 목록 수집 (네이버 금융).

ETF/ETN/스팩/리츠/우선주는 단타 기법 검증 대상에서 제외한다.
주의: 현재 상장 종목만 얻으므로 생존편향(survivorship bias)이 남는다 → 보고서에 명시.
"""
import os, sys, json, time
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get, INTERIM

API = "https://m.stock.naver.com/api/stocks/marketValue/{mk}"

def fetch_market(mk):
    rows, page = [], 1
    while True:
        j = get(API.format(mk=mk), params={"page": page, "pageSize": 100}).json()
        st = j.get("stocks", [])
        if not st:
            break
        rows += st
        if len(rows) >= j.get("totalCount", 0):
            break
        page += 1
        time.sleep(0.05)
    df = pd.DataFrame(rows)
    df["market"] = mk
    return df

EXCL_KW = ("스팩", "제1호", "리츠", "ETN", "인버스", "레버리지")

def main():
    dfs = [fetch_market(m) for m in ("KOSPI", "KOSDAQ")]
    df = pd.concat(dfs, ignore_index=True)
    print("raw rows:", len(df), "| stockEndType:", df["stockEndType"].value_counts().to_dict())
    # 보통주만: stockEndType == 'stock' (ETF/ETN 등 제외)
    u = df[df["stockEndType"] == "stock"].copy()
    # 우선주: 종목코드 끝자리가 0이 아니면 우선주/신주인수권 계열
    u = u[u["itemCode"].str.endswith("0")]
    # 스팩/리츠 등 이름 필터
    mask = ~u["stockName"].str.contains("|".join(EXCL_KW), na=False)
    u = u[mask]
    u = u[["itemCode", "stockName", "market", "closePrice", "accumulatedTradingValue"]]
    u = u.drop_duplicates("itemCode").reset_index(drop=True)
    out = os.path.join(INTERIM, "universe.csv")
    u.to_csv(out, index=False, encoding="utf-8-sig")
    print("universe:", len(u), "->", out)
    print(u["market"].value_counts().to_dict())

if __name__ == "__main__":
    main()
