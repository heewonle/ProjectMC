# -*- coding: utf-8 -*-
"""미국 전 종목 일봉 수집 — 금요일 효과의 타 시장 재현 검정용.

한국에서 찾은 규칙이 미국에서도 나타나는지 본다. 재현되면 보편 현상,
안 되면 한국 시장 구조(개인 비중·주말 관심)에 특유한 현상으로 좁혀진다.

종목 목록: NASDAQ Trader의 공식 상장목록 (ETF·테스트종목·워런트·유닛 제외)
가격: Yahoo Finance chart API, 2015~2026
주의: 현재 상장 종목만이라 생존편향이 남는다. 한국에서 측정한 편향 크기가
      0.01%p 수준이었으므로 요일 패턴 비교에는 영향이 작다고 본다.
"""
import os, sys, io, json, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd
import requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get, INTERIM, RAW_D, UA

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
import datetime as _dt
P1 = int(_dt.datetime(2015, 1, 1).timestamp())
P2 = int(_dt.datetime(2026, 9, 22).timestamp())
EXCL = ("Warrant", "Unit", "Right", "Preferred", "Depositary", "Notes",
        "% Note", "Debenture", "Trust Units", "Subscription")


def universe():
    h = {"User-Agent": UA}
    a = pd.read_csv(io.StringIO(requests.get(
        "https://www.nasdaqtrader.com/dynamic/symdir/nasdaqlisted.txt",
        headers=h, timeout=30).text), sep="|")
    b = pd.read_csv(io.StringIO(requests.get(
        "https://www.nasdaqtrader.com/dynamic/symdir/otherlisted.txt",
        headers=h, timeout=30).text), sep="|")
    a = a[a["Symbol"].notna() & (a["ETF"] == "N") & (a["Test Issue"] == "N")]
    a = a.rename(columns={"Symbol": "sym", "Security Name": "name"})[["sym", "name"]]
    b = b[b["ACT Symbol"].notna() & (b["ETF"] == "N") & (b["Test Issue"] == "N")]
    b = b.rename(columns={"ACT Symbol": "sym", "Security Name": "name"})[["sym", "name"]]
    u = pd.concat([a, b], ignore_index=True).drop_duplicates("sym")
    u = u[u["sym"].astype(str).str.fullmatch(r"[A-Z]{1,5}")]
    mask = ~u["name"].astype(str).str.contains("|".join(EXCL), case=False, na=False)
    u = u[mask].reset_index(drop=True)
    return u


def fetch(sym):
    r = get(URL.format(sym=sym), params={"period1": P1, "period2": P2,
                                         "interval": "1d", "events": "div,split"},
            tries=2, timeout=30)
    res = r.json().get("chart", {}).get("result")
    if not res:
        return None
    res = res[0]
    ts = res.get("timestamp")
    q = res.get("indicators", {}).get("quote", [{}])[0]
    if not ts or "close" not in q:
        return None
    adj = res.get("indicators", {}).get("adjclose", [{}])
    df = pd.DataFrame({"date": pd.to_datetime(ts, unit="s", utc=True).tz_convert(
        "America/New_York").normalize().tz_localize(None),
        "open": q["open"], "high": q["high"], "low": q["low"],
        "close": q["close"], "volume": q["volume"]})
    if adj and "adjclose" in adj[0]:
        df["adjclose"] = adj[0]["adjclose"]
        # 분할·배당 조정계수를 OHLC에 동일하게 적용 (일중 비율은 불변)
        f = df["adjclose"] / df["close"]
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] * f
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    if len(df) < 250:
        return None
    df["code"] = sym
    return df[["code", "date", "open", "high", "low", "close", "volume"]]


def main(limit=None):
    u = universe()
    syms = u["sym"].tolist()[:limit] if limit else u["sym"].tolist()
    print(f"미국 보통주 {len(syms)}종목 수집 시작", flush=True)
    out, fails, t0, done = [], [], time.time(), 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(fetch, s): s for s in syms}
        for f in as_completed(futs):
            try:
                d = f.result()
                out.append(d) if d is not None else fails.append(futs[f])
            except Exception:
                fails.append(futs[f])
            done += 1
            if done % 1000 == 0:
                el = time.time() - t0
                print(f"  {done}/{len(syms)} ok={len(out)} fail={len(fails)} "
                      f"{el:.0f}s (eta {el/done*(len(syms)-done):.0f}s)", flush=True)
    df = pd.concat(out, ignore_index=True)
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype("float32")
    df["volume"] = df["volume"].fillna(0).astype("int64")
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    p = os.path.join(RAW_D, "us_daily.parquet")
    df.to_parquet(p, index=False)
    print("saved", p, df.shape, "종목:", df["code"].nunique(), "실패:", len(fails))
    print("기간:", df["date"].min().date(), "~", df["date"].max().date())
    json.dump(fails, open(os.path.join(INTERIM, "us_fails.json"), "w"))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
