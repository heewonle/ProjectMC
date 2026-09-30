# -*- coding: utf-8 -*-
"""KRX 정규장 종가 기준 일봉 (Yahoo) — 네이버 일봉 종가 오염을 피하려고 받는다.

2026-09-30 발견: 넥스트레이드(NXT) 거래 종목은 **네이버 siseJson의 종가가 KRX 종가 단일가(15:30)가
아니라 NXT 애프터마켓(~20:00) 마지막 체결가**다. 고가·저가도 NXT를 포함한다. 시가는 KRX 시가다.
  - 2026-09-18~29, 14,498 종목일: NXT 거래 종목의 네이버 종가 = 15:30 단일가 13.1% / = 20:00 최종가 100%
  - 차이 중앙값 0.6%, 평균 0.9%, 최대 26%
Yahoo 일봉 종가는 15:30 단일가와 237/237 일치한다.

전일 종가는 가격제한폭·갭·이평선의 기준이므로, 분 단위 검정에서는 이 파일의 종가를 쓴다.
출력: data/interim/krx_daily_yahoo.parquet
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get, INTERIM

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
SUF = {"KOSPI": ".KS", "KOSDAQ": ".KQ"}
OUT = os.path.join(INTERIM, "krx_daily_yahoo.parquet")


def fetch(code, market):
    r = get(URL.format(sym=code + SUF[market]), params={"range": "2y", "interval": "1d"}, tries=3, timeout=30)
    res = r.json().get("chart", {}).get("result")
    if not res or not res[0].get("timestamp"):
        return None
    q = res[0]["indicators"]["quote"][0]
    dt = pd.to_datetime(res[0]["timestamp"], unit="s", utc=True).tz_convert("Asia/Seoul").tz_localize(None).normalize()
    df = pd.DataFrame({"date": dt, "open": q["open"], "high": q["high"], "low": q["low"],
                       "close": q["close"], "volume": q["volume"]}).dropna(subset=["close"])
    df = df[df["volume"] > 0]                                   # 거래정지일 제거
    df["code"] = code
    return df.drop_duplicates("date", keep="last")


def main():
    u = pd.read_csv(os.path.join(INTERIM, "universe.csv"), dtype={"itemCode": str})
    u = u[u["market"].isin(SUF)]
    out, fail, t0 = [], [], time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch, c, m): c for c, m in zip(u["itemCode"], u["market"])}
        for f in as_completed(futs):
            try:
                d = f.result()
                (out.append(d) if d is not None else fail.append(futs[f]))
            except Exception:
                fail.append(futs[f])
    df = pd.concat(out, ignore_index=True)
    df.to_parquet(OUT, index=False)
    print(f"{df.code.nunique()}종목 {len(df):,}행 {df.date.min().date()}~{df.date.max().date()}, "
          f"실패 {len(fail)}, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
