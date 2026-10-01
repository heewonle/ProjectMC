# -*- coding: utf-8 -*-
"""KRX 공식 종가(15:30 단일가) — 네이버 일봉 종가의 NXT 오염을 바로잡는다.

2026-09-14부터 네이버 일봉(siseJson·m.stock trend·price) 종가는 **넥스트레이드 애프터마켓
(~20:00) 최종가**다. 시가는 KRX 시가 그대로다. 2026-10-02 실측(9/30 종가):
    SK하이닉스  네이버 1,783,000 / Yahoo(KRX) 1,776,000   (+0.4%)
    삼성전자    네이버   269,500 / Yahoo(KRX)   268,500
Yahoo 일봉 종가는 KRX 단일가와 237/237 일치한다(fetch_krx_close.py 머리말).

전진검증이 이 값을 읽는 곳
  · settle.py  매수일 종가(buy_close) → 모델 수익·체결 충실도(T1)의 기준
  · pick.py    전일 종가(p_close) → 상한가 판정, RVOL 의 거래대금(close×volume)
  · refresh.py 가 매일 daily_long 을 네이버 값으로 덮어쓴다 → 그 뒤에 patch_long() 으로 바로잡는다.

옮기는 법 (Yahoo 와 네이버는 수정주가 기준이 다를 수 있다 — 수준을 그대로 쓰지 않는다)
    KRX 종가 = 네이버 시가 × (Yahoo 종가 / Yahoo 시가)
  같은 날 시가 비율이라 분할 등 기준 차이가 상쇄된다. 결과가 그날 네이버 고가~저가(NXT 포함 범위)를
  벗어나면 짝이 안 맞는 날로 보고 건드리지 않는다.
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import get, RAW_D, INTERIM

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
NXT_START = pd.Timestamp("2026-09-14")       # 네이버가 종가 정의를 바꾼 날
LONG = os.path.join(RAW_D, "daily_long.parquet")
AUDIT = os.path.join(INTERIM, "krx_close_patch.parquet")
_MKT = None


def _markets():
    global _MKT
    if _MKT is None:
        try:
            u = pd.read_csv(os.path.join(INTERIM, "universe.csv"), dtype={"itemCode": str})
            _MKT = dict(zip(u["itemCode"].str.zfill(6), u["market"]))
        except Exception:
            _MKT = {}
    return _MKT


def yahoo_daily(code, rng="3mo"):
    """Yahoo 일봉(KST 날짜). 시장을 모르면 .KS → .KQ 순으로 시도."""
    m = _markets().get(code)
    sufs = [".KS"] if m == "KOSPI" else [".KQ"] if m == "KOSDAQ" else [".KS", ".KQ"]
    for suf in sufs:
        try:
            r = get(URL.format(sym=code + suf), params={"range": rng, "interval": "1d"}, tries=3, timeout=20)
            res = r.json().get("chart", {}).get("result")
        except Exception:
            res = None
        if not res or not res[0].get("timestamp"):
            continue
        q = res[0]["indicators"]["quote"][0]
        dt = pd.to_datetime(res[0]["timestamp"], unit="s", utc=True).tz_convert("Asia/Seoul").tz_localize(None).normalize()
        df = pd.DataFrame({"date": dt, "y_open": q["open"], "y_close": q["close"], "y_vol": q["volume"]})
        df = df.dropna(subset=["y_open", "y_close"])
        df = df[(df["y_vol"] > 0) & (df["y_open"] > 0)]
        return df.drop_duplicates("date", keep="last")
    return None


def krx_close_from(naver, yahoo):
    """naver: date, open, high, low, close  /  yahoo: date, y_open, y_close
    → date 별 KRX 종가(정수)와 사용 여부. 짝이 안 맞는 날은 ok=False."""
    m = naver.merge(yahoo, on="date", how="left")
    k = m["open"] * (m["y_close"] / m["y_open"])
    same = (m["open"] - m["y_open"]).abs() < 0.5          # 같은 기준이면 Yahoo 종가를 그대로
    k = np.where(same, m["y_close"], k)
    k = np.round(k)
    ok = m["y_close"].notna() & (k >= m["low"] - 0.5) & (k <= m["high"] + 0.5) & (m["open"] > 0)
    m["krx_close"] = np.where(ok, k, np.nan)
    m["ok"] = ok
    return m


def krx_bars(code, start, end):
    """settle.py 용: [start, end] 구간의 KRX 종가. 반환 date(YYYYMMDD 문자열) → krx_close."""
    y = yahoo_daily(code, rng="6mo")
    if y is None:
        return {}
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    y = y[(y["date"] >= s) & (y["date"] <= e)]
    return {d.strftime("%Y%m%d"): float(c) for d, c in zip(y["date"], y["y_close"])}


def patch_long(since=NXT_START, workers=8, verbose=True):
    """daily_long 의 since 이후 종가를 KRX 종가로 바꾼다. 원래 값은 AUDIT 에 남긴다. 몇 번 돌려도 같다."""
    d = pd.read_parquet(LONG)
    since = pd.Timestamp(since)
    sel = d["date"] >= since
    if not sel.any():
        return dict(rows=0)
    recent = d.loc[sel, ["code", "date", "open", "high", "low", "close"]].copy()
    # 이미 패치했던 행이면 원래 네이버 종가를 AUDIT 에서 되살려 기준으로 쓴다(재실행해도 결과 동일)
    if os.path.exists(AUDIT):
        a = pd.read_parquet(AUDIT)[["code", "date", "naver_close"]]
        recent = recent.merge(a, on=["code", "date"], how="left")
        recent["naver_close"] = recent["naver_close"].fillna(recent["close"])
    else:
        recent["naver_close"] = recent["close"]
    days = (pd.Timestamp.today() - since).days
    rng = "3mo" if days < 80 else "6mo" if days < 170 else "1y"
    codes = sorted(recent["code"].unique())
    t0 = time.time()
    res, fail = [], []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(yahoo_daily, c, rng): c for c in codes}
        for f in as_completed(futs):
            c = futs[f]
            try:
                y = f.result()
            except Exception:
                y = None
            if y is None:
                fail.append(c)
                continue
            n = recent[recent["code"] == c]
            res.append(krx_close_from(n[["date", "open", "high", "low"]].assign(code=c), y))
    if not res:
        return dict(rows=int(sel.sum()), patched=0, failed=len(fail))
    m = pd.concat(res, ignore_index=True)
    m = m.merge(recent[["code", "date", "naver_close"]], on=["code", "date"], how="left")
    good = m[m["ok"]]
    # daily_long 갱신
    key = d.loc[sel].set_index(["code", "date"]).index
    newc = good.set_index(["code", "date"])["krx_close"]
    idx = d.index[sel][key.isin(newc.index)]
    d.loc[idx, "close"] = newc.reindex(key[key.isin(newc.index)]).values.astype(d["close"].dtype)
    tmp = LONG + ".tmp"
    d.to_parquet(tmp, index=False)
    os.replace(tmp, LONG)
    # 감사 기록 (원래 네이버 종가 보존)
    audit = good[["code", "date", "naver_close", "krx_close"]].copy()
    audit["patched_at"] = pd.Timestamp.now().floor("s")
    if os.path.exists(AUDIT):
        old = pd.read_parquet(AUDIT)
        audit = pd.concat([old, audit]).drop_duplicates(["code", "date"], keep="first")
    audit.to_parquet(AUDIT, index=False)
    diff = (good["krx_close"] != good["naver_close"])
    out = dict(rows=int(sel.sum()), patched=int(len(good)), changed=int(diff.sum()),
               skipped=int((~m["ok"]).sum()), failed=len(fail),
               median_gap=float((good.loc[diff, "naver_close"] / good.loc[diff, "krx_close"] - 1).abs().median()) if diff.any() else 0.0,
               secs=round(time.time() - t0))
    if verbose:
        print(f"KRX 종가 보정 {since.date()}~: 대상 {out['rows']:,}행 / 보정 {out['patched']:,} "
              f"(값이 바뀐 행 {out['changed']:,}, 차이 중앙 {out['median_gap']:.2%}) / "
              f"짝 불일치 건너뜀 {out['skipped']:,} / Yahoo 실패 {out['failed']}종목 / {out['secs']}초")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    patch_long()
