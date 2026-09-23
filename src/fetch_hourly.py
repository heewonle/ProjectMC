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

def universe_codes(lookback="2024-01-02"):
    """수집 대상 — 일봉에서 직접 뽑는다.

    예전에는 candidates.parquet(screen.py 산출물)을 읽고 날짜를 **2026-09-21 로
    박아** 두었다. 그래서 자동 갱신을 걸어도 새 후보가 영영 안 들어오고,
    실제로 시간봉이 2026-09-21 에서 멈춰 있었다.

    daily_long 은 매일 17:10 에 자동 갱신되므로 거기서 바로 뽑으면 수동 고리가
    사라진다. 규칙은 screen.py 와 같다 — 어느 날이든 거래대금 상위 20 또는
    RVOL 상위 20 에 든 적이 있는 종목.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run_regime import load_clean, RVOL_WIN
    d = load_clean()
    d = d[d["date"] >= lookback].sort_values(["code", "date"])
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["rvol"] = d["val"] / g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean().shift(1))
    r_val = d.groupby("date")["val"].rank(ascending=False, method="first")
    r_rv = d.groupby("date")["rvol"].rank(ascending=False, method="first")
    return sorted(set(d.loc[(r_val <= 20) | (r_rv <= 20), "code"].astype(str)))


def main(limit=None):
    u = pd.read_csv(os.path.join(INTERIM, "universe.csv"), dtype={"itemCode": str})
    codes = universe_codes()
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
    # 기존 파일과 합친다. 통째로 덮어쓰면 **이번에 실패한 종목의 과거가
    # 통째로 사라진다.** 2026-09-23 실행에서 2,350종목 중 96종목이 실패했다.
    # 매일 도는 작업이라 실패 종목이 매번 바뀌면 패널이 들썩인다.
    p = os.path.join(RAW_H, "hourly.parquet")
    if os.path.exists(p):
        try:
            old_df = pd.read_parquet(p)
            keep = set(old_df["code"]) - set(df["code"])
            if keep:
                print(f"  이번에 못 받은 {len(keep)}종목은 기존 데이터를 유지한다")
                df = pd.concat([df, old_df[old_df["code"].isin(keep)]],
                               ignore_index=True)
            df = df.drop_duplicates(subset=["code", "dt"], keep="first")
        except Exception as e:
            print(f"  !! 기존 파일 병합 실패 ({e}) — 덮어쓴다")
    df = df.sort_values(["code", "dt"]).reset_index(drop=True)
    df.to_parquet(p, index=False)
    print("saved", p, df.shape, "codes:", df["code"].nunique(), "fails:", len(fails))
    json.dump(fails, open(os.path.join(INTERIM, "hourly_fails.json"), "w"))

if __name__ == "__main__":
    main(limit=int(sys.argv[1]) if len(sys.argv) > 1 else None)
