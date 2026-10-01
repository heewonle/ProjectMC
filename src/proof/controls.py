# -*- coding: utf-8 -*-
"""트랙 C 대조군 — '안 통한다'는 결론도 실시간으로 확인한다 (무주문).

C2 미국 급등 다음날 추격: 미국 S&P500 이 직전 세션 +1% 이상 오른 날, 한국에서 KOSPI200 ETF(069500)를
    시가 단일가에 사서 종가 단일가에 판다. 왕복 수수료 0.03%(ETF 거래세 없음).
    SCALPING_ARENA2: 1997~2008 −0.160%, 2009~2026 −0.110% — 두 표본 모두 음수로 재현된 '하지 말 것' 규칙.
    (C1 장중 복합신호는 src/live/track.py 가 이미 사전등록·기록 중이다 — track_frozen.json)

매일 18시 auto.py track 이 record() 를 부른다 → results/proof/trackC/us_chase.csv (+ 증명 장부)
시가는 네이버(KRX 시가), 종가는 KRX 종가(Yahoo) — 네이버 종가는 NXT 오염(krx_close.py).

    python src/proof/controls.py [history]
"""
import os, sys, re, datetime as _dt
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (HERE, os.path.join(ROOT, "src"), os.path.join(ROOT, "src", "live")):
    if p not in sys.path:
        sys.path.insert(0, p)
import ledger as L          # noqa: E402
from common import get       # noqa: E402

DIR = os.path.join(L.DIR, "trackC")
ETF = "069500"
FEE_RT = 0.0003
THRESH = 0.01
ROW = re.compile(r'\["(\d{8})",\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)')


def spx(rng="1mo"):
    # range=max 는 일봉을 주지 않는다(3개월 간격으로 내려온다 — 첫 계산에서 '연 164회'로 드러났다).
    # 긴 구간은 period1/period2 로 일봉을 직접 요청한다.
    if rng == "max":
        import time as _t
        params = {"period1": 1225497600, "period2": int(_t.time()), "interval": "1d"}   # 2008-11-01~
    else:
        params = {"range": rng, "interval": "1d"}
    r = get("https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC", params=params)
    res = r.json()["chart"]["result"][0]
    dt = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    c = pd.Series(res["indicators"]["quote"][0]["close"], index=dt).dropna()
    c = c[~c.index.duplicated(keep="last")]
    return c.pct_change().dropna()


def etf_naver(start, end):
    r = get("https://api.finance.naver.com/siseJson.naver",
            params={"symbol": ETF, "requestType": 1, "startTime": start, "endTime": end, "timeframe": "day"})
    rows = ROW.findall(r.text)
    d = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close"])
    d["date"] = pd.to_datetime(d["date"])
    for c in ("open", "close"):
        d[c] = d[c].astype(float)
    return d.set_index("date")


def signals(us, kr_dates):
    """한국 거래일 D 의 신호 = D 보다 앞선 마지막 미국 세션 수익 ≥ +1%."""
    out = []
    for d in kr_dates:
        prev = us[us.index < d]
        if len(prev):
            out.append((d, prev.index[-1], float(prev.iloc[-1])))
    s = pd.DataFrame(out, columns=["date", "us_date", "us_ret"]).set_index("date")
    return s[s["us_ret"] >= THRESH]


def history(start="20090101", end="20260911"):
    """사전등록용 과거 값 — NXT 이전(2026-09-11)까지만, 네이버 시가·종가."""
    e = etf_naver(start, end)
    us = spx("max")
    sig = signals(us, e.index)
    t = e.loc[sig.index]
    net = t["close"] / t["open"] - 1 - FEE_RT
    return pd.DataFrame({"us_ret": sig["us_ret"], "net": net})


def record(today=None):
    """오늘 신호가 있었으면 기록 (장 마감 후). 이미 있으면 건너뜀."""
    import krx_calendar as cal
    import krx_close
    today = pd.Timestamp(today or _dt.date.today())
    if not cal.is_trading_day(today.date()):
        return None
    os.makedirs(DIR, exist_ok=True)
    path = os.path.join(DIR, "us_chase.csv")
    old = pd.read_csv(path, parse_dates=["date"]) if os.path.exists(path) else pd.DataFrame()
    if len(old) and (old["date"] == today).any():
        return None
    us = spx("1mo")
    sig = signals(us, [today])
    if sig.empty:
        print(f"트랙 C2 {today.date()}: 신호 없음 (직전 미국 {us[us.index < today].iloc[-1]:+.2%})")
        return None
    e = etf_naver(today.strftime("%Y%m%d"), today.strftime("%Y%m%d"))
    y = krx_close.yahoo_daily(ETF, rng="5d")
    kc = y.set_index("date")["y_close"].get(today) if y is not None else None
    if today not in e.index or kc is None:
        print(f"트랙 C2 {today.date()}: 신호 있음, 그러나 시가/KRX 종가 미확보 — 다음 실행에 다시")
        return None
    op = float(e.loc[today, "open"])
    net = float(kc) / op - 1 - FEE_RT
    row = dict(date=today.date().isoformat(), us_date=str(sig["us_date"].iloc[0].date()), us_ret=float(sig["us_ret"].iloc[0]),
               open=op, close_krx=float(kc), net=net, mode="paper", source="realtime")
    pd.concat([old, pd.DataFrame([row])]).to_csv(path, index=False, encoding="utf-8-sig")
    L.append([dict(track="C", system="research", kind="control", key=f"C:research:us_chase:{row['date']}",
                   mode="paper", source="realtime", payload=row)])
    print(f"트랙 C2 {row['date']}: 미국 {row['us_ret']:+.2%} 다음날 추격 → {net:+.3%}")
    return row


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "history" in sys.argv:
        h = history()
        h.to_csv(os.path.join(L.DIR, "history_C2.csv"), encoding="utf-8-sig")
        x = h["net"]
        print(f"2009~2026-09-11: {len(x)}회, 회당 {x.mean():+.4%}, 표준편차 {x.std():.4%}, "
              f"t {x.mean()/x.std()*np.sqrt(len(x)):+.2f}, 연 {len(x)/17.7:.1f}회")
    else:
        record()
