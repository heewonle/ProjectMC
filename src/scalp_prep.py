# -*- coding: utf-8 -*-
"""스캘핑 검정용 패널 준비.

1) 최근 일봉(네이버 siseJson)을 새로 받아 D-1 정보로 매매일 D의 유니버스를 정한다.
   기존 daily_clean.parquet 은 9/21 15:24 수집분이라 그 뒤가 없다.
2) 1분봉을 정규장(09:00~15:19)으로 자르고 유니버스 종목만 남긴다.
   - 네이버 분봉에는 넥스트레이드 애프터마켓(15:30~20:00)이 섞여 온다 → 제거.
   - 15:20~15:29 는 종가 동시호가라 봉이 없다. 15:30 봉(종가 단일가)은 별도 열로 보관.
3) 5분봉(Yahoo, 60일)도 같은 규칙으로 패널화한다 — 1분봉 6일의 표본 부족을 보완하는 2층.
   전 종목 5분봉(fetch_5m_all)을 쓴다. 이전 판의 723종목 풀은 '그 기간에 뜨거워진 종목'이라 사후선택이었다.
4) 전일 종가는 KRX 종가(Yahoo 일봉)다. 네이버 일봉 종가는 NXT 애프터마켓 최종가라 갭·상한가 기준이 틀어진다.

유니버스 (모두 D-1 종가까지의 정보만):
  inplay : 전일 거래대금 상위 30 ∪ 전일 RVOL(거래대금/20일평균) 상위 30   ← 스캘퍼가 실제로 보는 종목
  liquid : 전일 거래대금 상위 100                                           ← 호가가 두꺼운 대조군
  공통 필터: 전일 종가 ≥ 1,000원, 전일 거래대금 ≥ 10억, 20일 평균 ≥ 3억, 최근 20일 정지 이력 없음
"""
import os, sys, glob, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get, INTERIM, DATA, RAW_H
from fetch_daily import URL as SISE, ROW

RAW_M = os.path.join(DATA, "raw", "minute")
DAILY = os.path.join(INTERIM, "scalp_daily.parquet")


def fetch_daily(code, start, end):
    r = get(SISE, params={"symbol": code, "requestType": 1, "startTime": start,
                          "endTime": end, "timeframe": "day"})
    rows = ROW.findall(r.text)
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume", "frgn"])
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = code
    return df.drop(columns="frgn")


def refresh_daily(end):
    if os.path.exists(DAILY):
        d = pd.read_parquet(DAILY)
        if d["date"].max() >= pd.Timestamp(end):
            return d
    u = pd.read_csv(os.path.join(INTERIM, "universe.csv"), dtype={"itemCode": str})
    out = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_daily, c, "20260501", end) for c in u["itemCode"]]
        for f in as_completed(futs):
            try:
                x = f.result()
                if x is not None:
                    out.append(x)
            except Exception:
                pass
    d = pd.concat(out, ignore_index=True)
    d = d.merge(u[["itemCode", "market"]].rename(columns={"itemCode": "code"}), on="code", how="left")
    d.to_parquet(DAILY, index=False)
    print(f"일봉 갱신: {d.code.nunique()}종목 {len(d):,}행 ~{d.date.max().date()}")
    return d


def krx_daily():
    """KRX 종가 기준 일봉(Yahoo). 네이버 일봉 종가는 NXT 애프터마켓 최종가라 전일종가·갭·상한가 기준으로 못 쓴다."""
    p = os.path.join(INTERIM, "krx_daily_yahoo.parquet")
    if not os.path.exists(p):
        import fetch_krx_close
        fetch_krx_close.main()
    d = pd.read_parquet(p)
    u = pd.read_csv(os.path.join(INTERIM, "universe.csv"), dtype={"itemCode": str})
    return d.merge(u[["itemCode", "market"]].rename(columns={"itemCode": "code"}), on="code", how="left")


def universe(d, days):
    d = d.sort_values(["code", "date"]).copy()
    d["halt"] = (d["open"] == 0) | (d["volume"] == 0)       # 함정 1: 정지일은 0으로 온다
    d["val"] = d["close"] * d["volume"]
    g = d.groupby("code")
    d["val_ma20"] = g["val"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    d["halt20"] = g["halt"].transform(lambda s: s.rolling(20, min_periods=1).max())
    d["rvol"] = d["val"] / d["val_ma20"]
    # D-1 값을 D 행에 붙인다 (시장 거래일 달력 기준 — 함정 6)
    cal = np.sort(d.loc[~d["halt"], "date"].unique())
    prev = dict(zip(cal[1:], cal[:-1]))
    rows = []
    for D in days:
        P = prev.get(np.datetime64(D))
        if P is None:
            continue
        x = d[(d["date"] == P) & ~d["halt"]].copy()
        x = x[(x["close"] >= 1000) & (x["val"] >= 1e9) & (x["val_ma20"] >= 3e8) & (x["halt20"] == 0)]
        x["rank_val"] = x["val"].rank(ascending=False)
        x["rank_rvol"] = x["rvol"].rank(ascending=False)
        x["inplay"] = (x["rank_val"] <= 30) | (x["rank_rvol"] <= 30)
        x["liquid"] = x["rank_val"] <= 100
        x = x[x["inplay"] | x["liquid"]]
        x["date"] = pd.Timestamp(D)
        rows.append(x[["date", "code", "market", "close", "val", "rvol", "rank_val",
                       "rank_rvol", "inplay", "liquid"]].rename(columns={"close": "p_close", "val": "p_val"}))
    return pd.concat(rows, ignore_index=True)


def minute_panel(uni):
    fs = sorted(glob.glob(os.path.join(RAW_M, "*.parquet")))
    m = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    m["date"] = m["dt"].dt.normalize()
    hm = m["dt"].dt.hour * 100 + m["dt"].dt.minute
    auction = m[hm == 1530][["code", "date", "close"]].rename(columns={"close": "close_auc"})
    m = m[(hm >= 900) & (hm <= 1519)]
    m = m.merge(uni[["date", "code"]], on=["date", "code"])
    m = m.merge(auction, on=["code", "date"], how="left")
    return m.sort_values(["code", "dt"]).reset_index(drop=True)


def five_min_panel(d):
    b = pd.read_parquet(os.path.join(RAW_H, "bars_5m_all.parquet"))   # 전 종목 (사후선택 없음)
    b["dt"] = b["dt"].dt.tz_localize(None)
    b["date"] = b["dt"].dt.normalize()
    b = b[b["date"] < pd.Timestamp.now().normalize()]
    hm = b["dt"].dt.hour * 100 + b["dt"].dt.minute
    b = b[(hm >= 900) & (hm <= 1515)]           # 15:15 봉 = 15:15~15:20, 동시호가 직전까지
    uni = universe(d, sorted(b["date"].unique()))
    b = b.merge(uni[["date", "code"]], on=["date", "code"])
    # 일봉(수정주가)과 분봉(원가격) 기준이 다른 종목일 제외 + 장마감 = KRX 종가 단일가 (run_youtube와 같은 처리)
    dd = d[["code", "date", "open", "close"]].rename(columns={"open": "d_open", "close": "close_auc"})
    b = b.merge(dd, on=["code", "date"], how="left")
    o_first = b.sort_values("dt").groupby(["code", "date"])["open"].transform("first")
    b = b[(b["d_open"] / o_first - 1).abs() <= 0.002].drop(columns="d_open")
    return b.sort_values(["code", "dt"]).reset_index(drop=True), uni


def main():
    days = sorted(pd.to_datetime([os.path.basename(f)[:8] for f in glob.glob(os.path.join(RAW_M, "*.parquet"))]))
    d = krx_daily()
    uni = universe(d, days)
    uni.to_parquet(os.path.join(INTERIM, "scalp_universe_1m.parquet"), index=False)
    m = minute_panel(uni)
    m.to_parquet(os.path.join(INTERIM, "scalp_min1.parquet"), index=False)
    print(f"1분봉 패널: {m['date'].nunique()}일 {m.groupby(['code','date']).ngroups:,}종목일 {len(m):,}봉")
    print(uni.groupby("date")[["inplay", "liquid"]].sum())
    b, uni5 = five_min_panel(d)
    b.to_parquet(os.path.join(INTERIM, "scalp_min5.parquet"), index=False)
    uni5.to_parquet(os.path.join(INTERIM, "scalp_universe_5m.parquet"), index=False)
    print(f"5분봉 패널: {b['date'].nunique()}일 {b.groupby(['code','date']).ngroups:,}종목일 {len(b):,}봉")


if __name__ == "__main__":
    main()
