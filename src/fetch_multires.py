# -*- coding: utf-8 -*-
"""해상도 민감도 실험용 분봉 수집 (5m / 15m / 30m).

Yahoo는 60분 미만 봉을 최근 60일까지만 준다 → 2026-06-26 ~ 2026-09-21 구간 한정.
같은 구간의 60분봉과 비교해 'ORB 결과가 봉 해상도에 따라 뒤집히는가'를 검정한다.
"""
import os, sys, json, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get, INTERIM, RAW_H

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
SUF = {"KOSPI": ".KS", "KOSDAQ": ".KQ"}
WIN = ("2026-06-26", "2026-09-21")

def fetch(code, market, interval):
    r = get(URL.format(sym=code + SUF[market]),
            params={"range": "60d", "interval": interval, "includePrePost": "false"},
            tries=3, timeout=30)
    res = r.json().get("chart", {}).get("result")
    if not res:
        return None
    res = res[0]
    ts, q = res.get("timestamp"), res.get("indicators", {}).get("quote", [{}])[0]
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

def main():
    u = pd.read_csv(os.path.join(INTERIM, "universe.csv"), dtype={"itemCode": str})
    mkt = dict(zip(u["itemCode"], u["market"]))
    c = pd.read_parquet(os.path.join(INTERIM, "candidates.parquet"))
    w = c[c["date"].between(*WIN)]
    codes = sorted(set(w[(w.rank_rvol <= 20) | (w.rank_val <= 20)]["code"]))
    codes = [(x, mkt.get(x)) for x in codes if mkt.get(x) in SUF]
    print(f"대상 {len(codes)}종목 × 3해상도")
    for interval in ("30m", "15m", "5m"):
        out, fail, t0 = [], [], time.time()
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(fetch, a, b, interval): a for a, b in codes}
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    d = f.result()
                    (out.append(d) if d is not None else fail.append(futs[f]))
                except Exception:
                    fail.append(futs[f])
        df = pd.concat(out, ignore_index=True)
        for c_ in ("open", "high", "low", "close"):
            df[c_] = df[c_].astype("float32")
        df["volume"] = df["volume"].fillna(0).astype("int64")
        p = os.path.join(RAW_H, f"bars_{interval}.parquet")
        df.to_parquet(p, index=False)
        print(f"  {interval}: {df.shape} 종목={df['code'].nunique()} 실패={len(fail)} "
              f"({time.time()-t0:.0f}s) -> {p}", flush=True)

if __name__ == "__main__":
    main()
