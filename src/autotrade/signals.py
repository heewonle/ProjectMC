# -*- coding: utf-8 -*-
"""신호 — 연구 코드와 같은 정의를 그대로 쓴다.

위성 (SCALPING_ARENA2.md H1, SCALPING_OPERATIONS.md ⑤)
  us(D) = S&P500 종가[뉴욕 날짜 < D 인 마지막 세션] / 종가[뉴욕 날짜 < 직전 한국 거래일 인 마지막 세션] - 1
        (src/arena2/cand_4/run.py us_signal 과 같다. 미국 휴장이면 0)
  실행 = us ≤ SAT_THRESHOLD, 그리고(선택) 전날 코스피 종가 < 200일 이동평균
코어 (REPORT §5, src/live/pick.py)
  휴장 2일 이상인 날 15:20 전에 RVOL 상위 선정 → 종가 단일가 매수
"""
import os, sys, datetime as _dt
import numpy as np, pandas as pd, requests

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(SRC, "live"))
import krx_calendar as cal                                   # noqa: E402

UA = {"User-Agent": "Mozilla/5.0"}


def yahoo_daily(sym, days=400):
    now = int(_dt.datetime.now().timestamp())
    r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}", headers=UA, timeout=20,
                     params={"period1": now - days * 86400, "period2": now, "interval": "1d"})
    j = r.json()["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    dt = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert(j["meta"]["exchangeTimezoneName"]) \
        .tz_localize(None).normalize()
    return pd.DataFrame({"date": dt, "open": q["open"], "close": q["close"]}).dropna().drop_duplicates(
        "date", keep="last").set_index("date").sort_index()


def prev_trading_day(d):
    x = d - _dt.timedelta(days=1)
    for _ in range(20):
        if cal.is_trading_day(x):
            return x
        x -= _dt.timedelta(days=1)
    raise RuntimeError("직전 거래일을 찾지 못했다")


def us_return(today, spx=None):
    """today(한국 거래일) 09:00 전에 확정된 미국 누적 수익. spx: 뉴욕 날짜 인덱스 종가 Series."""
    spx = yahoo_daily("^GSPC")["close"] if spx is None else spx
    dp = prev_trading_day(today)
    a = spx[spx.index < pd.Timestamp(today)]
    b = spx[spx.index < pd.Timestamp(dp)]
    if len(a) == 0 or len(b) == 0:
        return np.nan, None
    return a.iloc[-1] / b.iloc[-1] - 1, str(a.index[-1].date())


def kospi_below_200dma(today, ks=None):
    """전날까지의 코스피 종가 기준. 시가 단일가 주문 전에 안다."""
    ks = yahoo_daily("^KS11")["close"] if ks is None else ks
    k = ks[ks.index < pd.Timestamp(today)]
    if len(k) < 200:
        return None
    return bool(k.iloc[-1] < k.iloc[-200:].mean())


def satellite(today, threshold, regime_filter, spx=None, ks=None):
    us, us_date = us_return(today, spx)
    below = kospi_below_200dma(today, ks) if regime_filter else None
    fire = bool(us == us and us <= threshold)
    trade = fire and (below is not False if regime_filter else True)
    return {"us_ret": None if us != us else float(us), "us_session": us_date, "fire": fire,
            "kospi_below_200dma": below, "trade": trade,
            "virtual_only": bool(fire and not trade)}


def core_signal(today):
    is_sig, ndays, nxt = cal.signal(today)
    return {"is_signal": bool(is_sig), "closure_days": int(ndays), "resume": str(nxt) if nxt else None}


def selftest():
    # 미국 신호: 월요일 D, 직전 한국 거래일은 금요일 → 뉴욕 금요일 세션 하나만
    spx = pd.Series([100.0, 97.0, 96.0], index=pd.to_datetime(["2026-09-24", "2026-09-25", "2026-09-28"]))
    # D=2026-09-28(월) → 직전 한국 거래일 2026-09-23(수, 추석 연휴 전), 뉴욕 < 9/28 마지막 = 9/25, < 9/23 없음 → nan
    r, _ = us_return(_dt.date(2026, 9, 28), spx)
    assert r != r
    spx2 = pd.Series([100.0, 99.0, 97.0, 96.0], index=pd.to_datetime(["2026-09-22", "2026-09-24", "2026-09-25", "2026-09-28"]))
    r, d = us_return(_dt.date(2026, 9, 28), spx2)                 # 9/22 → 9/25 누적 (9/24, 9/25 두 세션)
    assert abs(r - (97 / 100 - 1)) < 1e-12 and d == "2026-09-25"
    # 룩어헤드 교란: 뉴욕 날짜 ≥ D 인 값은 영향 없음
    spx3 = spx2.copy(); spx3.loc[pd.Timestamp("2026-09-28")] = 1.0
    assert us_return(_dt.date(2026, 9, 28), spx3)[0] == r
    # 국면: 200일 전부 100, 전날 90 → 아래
    ks = pd.Series(np.r_[np.full(199, 100.0), 90.0], index=pd.bdate_range("2025-01-01", periods=200))
    assert kospi_below_200dma(ks.index[-1].date() + _dt.timedelta(days=1), ks) is True
    s = satellite(_dt.date(2026, 9, 28), -0.02, True, spx2, ks)
    assert s["fire"] and s["trade"]
    return 5
