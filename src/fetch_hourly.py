# -*- coding: utf-8 -*-
"""60분봉 수집 (Yahoo Finance chart API).

주의: Yahoo는 1h 데이터에 대해 period1/period2 지정 시 730일 제한을 걸지만,
range=730d 로 요청하면 약 3년치(2023-09~)를 반환한다. 이를 이용한다.
출력: data/raw/hourly/hourly.parquet
"""
import os, sys, time, random, json
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get, INTERIM, RAW_H

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
SUF = {"KOSPI": ".KS", "KOSDAQ": ".KQ"}

def fetch(code, market):
    sym = code + SUF[market]
    r = get(URL.format(sym=sym), params={"range": "730d", "interval": "1h",
                                         "includePrePost": "false"}, tries=3, timeout=30)
    j = r.json().get("chart", {})
    res = j.get("result")
    if not res:
        return None
    res = res[0]
    ts = res.get("timestamp")
    q = res.get("indicators", {}).get("quote", [{}])[0]
    if not ts or "close" not in q:
        return None
    dt = pd.to_datetime(ts, unit="s", utc=True).tz_convert("Asia/Seoul")
    df = pd.DataFrame({"dt": dt, "open": q["open"], "high": q["high"],
                       "low": q["low"], "close": q["close"], "volume": q["volume"]})
    df = df.dropna(subset=["open", "high", "low", "close"])
    if df.empty:
        return None
    df["code"] = code
    return df

def main(limit=None):
    u = pd.read_csv(os.path.join(INTERIM, "universe.csv"), dtype={"itemCode": str})
    c = pd.read_parquet(os.path.join(INTERIM, "candidates.parquet"))
    c = c[c["date"].between("2024-01-02", "2026-09-21")]
    codes = sorted(set(c[(c.rank_rvol <= 20) | (c.rank_val <= 20)]["code"]))
    mkt = dict(zip(u["itemCode"], u["market"]))
    codes = [(x, mkt.get(x)) for x in codes if mkt.get(x) in SUF]
    if limit:
        codes = codes[:limit]
    print(f"대상 {len(codes)}종목 수집 시작", flush=True)
    out, fails, t0 = [], [], time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch, c_, m): c_ for c_, m in codes}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                d = f.result()
                (out.append(d) if d is not None else fails.append(futs[f]))
            except Exception:
                fails.append(futs[f])
            if i % 200 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(codes)} ok={len(out)} fail={len(fails)} "
                      f"{el:.0f}s (eta {el/i*(len(codes)-i):.0f}s)", flush=True)
    df = pd.concat(out, ignore_index=True)
    for c_ in ("open", "high", "low", "close"):
        df[c_] = df[c_].astype("float32")
    df["volume"] = df["volume"].fillna(0).astype("int64")
    p = os.path.join(RAW_H, "hourly.parquet")
    df.to_parquet(p, index=False)
    print("saved", p, df.shape, "codes:", df["code"].nunique(), "fails:", len(fails))
    json.dump(fails, open(os.path.join(INTERIM, "hourly_fails.json"), "w"))

if __name__ == "__main__":
    main(limit=int(sys.argv[1]) if len(sys.argv) > 1 else None)
