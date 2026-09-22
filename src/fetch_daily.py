# -*- coding: utf-8 -*-
"""전 종목 일봉 수집 (네이버 siseJson). 수정주가 기준.

출력: data/raw/daily/daily.parquet  (code, date, open, high, low, close, volume, frgn)
"""
import os, sys, re, time, json, datetime as _dt
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get, INTERIM, RAW_D

URL = "https://api.finance.naver.com/siseJson.naver"
START = "20230601"
# 종료일은 실행 시점으로 잡는다. 고정해두면 전진검증에서 전일 데이터가 비어
# pick.py의 '로컬 일봉이 전일까지가 아니다' 경고로 이어진다.
END = os.environ.get("FETCH_END") or _dt.date.today().strftime("%Y%m%d")
ROW = re.compile(r'\["(\d{8})",\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*(\d+),\s*([\d.\-]+)\]')

def fetch(code):
    r = get(URL, params={"symbol": code, "requestType": 1,
                         "startTime": START, "endTime": END, "timeframe": "day"})
    rows = ROW.findall(r.text)
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume", "frgn"])
    for c in ("open", "high", "low", "close", "volume", "frgn"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["code"] = code
    return df

def main():
    u = pd.read_csv(os.path.join(INTERIM, "universe.csv"), dtype={"itemCode": str})
    codes = u["itemCode"].tolist()
    out, fails = [], []
    done = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(fetch, c): c for c in codes}
        for f in as_completed(futs):
            c = futs[f]
            try:
                d = f.result()
                if d is not None and len(d):
                    out.append(d)
                else:
                    fails.append(c)
            except Exception as e:
                fails.append(c)
            done += 1
            if done % 250 == 0:
                print(f"  {done}/{len(codes)} ok={len(out)} fail={len(fails)}", flush=True)
    df = pd.concat(out, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    p = os.path.join(RAW_D, "daily.parquet")
    df.to_parquet(p, index=False)
    print("saved", p, df.shape, "codes:", df['code'].nunique(), "fails:", len(fails))
    print("date range:", df["date"].min().date(), "~", df["date"].max().date())
    json.dump(fails, open(os.path.join(INTERIM, "daily_fails.json"), "w"))

if __name__ == "__main__":
    main()
