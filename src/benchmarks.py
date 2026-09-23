# -*- coding: utf-8 -*-
"""벤치마크: KOSPI/KOSDAQ 지수, 삼성전자, 후보종목 동일비중 buy&hold."""
import os, sys, re
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get, INTERIM, RESULTS

ROW = re.compile(r'\["?(\d{8})"?,\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*(\d+)')
START, END = "2024-01-02", "2026-09-21"


def _today():
    """종료일을 박아두면 지수가 그 날짜에서 멈춘다.

    실제로 fetch_hourly.py 가 같은 이유로 2026-09-21 에서 멈춰 있었다.
    기본값은 항상 오늘이어야 한다.
    """
    import datetime as _dt
    return _dt.date.today().strftime("%Y%m%d")


def index_series(sym, start="20231201", end=None):
    end = end or _today()
    r = get("https://api.finance.naver.com/siseJson.naver",
            params={"symbol": sym, "requestType": 1,
                    "startTime": start, "endTime": end, "timeframe": "day"})
    rows = ROW.findall(r.text)
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df["close"] = df["close"].astype(float)
    return df.set_index("date")["close"]

def main(init=100_000):
    out = []
    for sym, nm in (("KOSPI", "KOSPI 지수"), ("KOSDAQ", "KOSDAQ 지수")):
        s = index_series(sym)
        s = s[(s.index >= START) & (s.index <= END)]
        out.append((nm, s))
    d = pd.read_parquet(os.path.join(INTERIM, "daily_clean.parquet"))
    for code, nm in (("005930", "삼성전자 보유"), ("000660", "SK하이닉스 보유")):
        s = d[(d.code == code)].set_index("date")["close"].astype(float)
        s = s[(s.index >= START) & (s.index <= END)]
        out.append((nm, s))
    rows = []
    for nm, s in out:
        eq = init * s / s.iloc[0]
        tot = eq.iloc[-1] / init - 1
        dd = (eq / eq.cummax() - 1).min()
        dr = eq.pct_change().dropna()
        rows.append(dict(벤치마크=nm, 최종자산=round(eq.iloc[-1]), 총수익률=tot,
                         연환산=(1 + tot) ** (252 / len(eq)) - 1, MDD=dd,
                         Sharpe=dr.mean() / dr.std() * np.sqrt(252)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "benchmarks.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200, "display.unicode.east_asian_width", True)
    print(df.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    return df

if __name__ == "__main__":
    main()
