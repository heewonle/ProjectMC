# -*- coding: utf-8 -*-
"""1분봉 수집 (네이버 api.stock) — 스캘핑 검정용.

네이버는 1분봉을 **최근 약 8거래일**만 준다(startDateTime을 더 과거로 줘도 빈 목록).
과거를 소급할 방법이 없으므로, 받을 수 있는 만큼 받고 이후는 매일 누적한다.

  - 대상: universe.csv 전 종목. '그날 뜨거운 종목'은 분석 단계에서 D-1 정보로 고른다.
  - 거래량은 누적값(accumulatedTradingVolume)으로 온다 → 일자별 diff.
  - 당일 봉은 16시 이후에만 저장한다(15:20~15:30 종가 동시호가 미확정 — 함정 8).
  - 출력: data/raw/minute/YYYYMMDD.parquet (날짜별 1파일, 이미 있으면 건너뜀)
"""
import os, sys, time, json
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get, INTERIM, DATA

RAW_M = os.path.join(DATA, "raw", "minute")
os.makedirs(RAW_M, exist_ok=True)
URL = "https://api.stock.naver.com/chart/domestic/item/{code}/minute"


def fetch(code, start):
    r = get(URL.format(code=code), params={"startDateTime": start + "0900",
            "endDateTime": datetime.now().strftime("%Y%m%d") + "1600"}, tries=3, timeout=30)
    j = r.json()
    if not j:
        return None
    df = pd.DataFrame(j).rename(columns={
        "localDateTime": "dt", "openPrice": "open", "highPrice": "high",
        "lowPrice": "low", "currentPrice": "close", "accumulatedTradingVolume": "cumvol"})
    df["dt"] = pd.to_datetime(df["dt"], format="%Y%m%d%H%M%S")
    df["date"] = df["dt"].dt.normalize()
    df = df.sort_values("dt")
    # 누적 거래량 → 분 거래량 (일자별 리셋)
    df["volume"] = df.groupby("date")["cumvol"].diff().fillna(df["cumvol"]).clip(lower=0)
    df["code"] = code
    return df[["code", "date", "dt", "open", "high", "low", "close", "volume"]]


def main():
    u = pd.read_csv(os.path.join(INTERIM, "universe.csv"), dtype={"itemCode": str})
    codes = u["itemCode"].tolist()
    have = {f[:8] for f in os.listdir(RAW_M) if f.endswith(".parquet")}
    now = datetime.now()
    today = now.strftime("%Y%m%d")
    start = (pd.Timestamp(now) - pd.Timedelta(days=21)).strftime("%Y%m%d")
    print(f"대상 {len(codes)}종목, 보유 {len(have)}일, 시작 {start}")
    out, fail, t0 = [], [], time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch, c, start): c for c in codes}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                d = f.result()
                if d is not None:
                    out.append(d)
            except Exception:
                fail.append(futs[f])
            if i % 500 == 0:
                print(f"  {i}/{len(codes)}  {time.time()-t0:.0f}s  실패 {len(fail)}")
    df = pd.concat(out, ignore_index=True)
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype("float32")
    df["volume"] = df["volume"].astype("int64")
    saved = []
    for d, g in df.groupby("date"):
        key = d.strftime("%Y%m%d")
        if key in have:
            continue
        if key == today and now.hour < 16:
            print(f"  {key}: 장 마감 전, 저장 안 함")
            continue
        # 종목 수가 평소의 절반 미만이면 불완전 수집으로 보고 저장하지 않는다
        if g["code"].nunique() < 0.5 * len(codes):
            print(f"  {key}: 종목 {g['code'].nunique()}개, 불완전해서 건너뜀")
            continue
        g.drop(columns="date").to_parquet(os.path.join(RAW_M, key + ".parquet"), index=False)
        saved.append((key, g["code"].nunique(), len(g)))
    for s in saved:
        print(f"  저장 {s[0]}: {s[1]}종목 {s[2]:,}행")
    json.dump({"run": now.isoformat(), "fail": fail, "saved": [s[0] for s in saved]},
              open(os.path.join(INTERIM, "minute_fetch_log.json"), "w"), ensure_ascii=False)
    print(f"완료 {time.time()-t0:.0f}s, 실패 {len(fail)}")


if __name__ == "__main__":
    main()
