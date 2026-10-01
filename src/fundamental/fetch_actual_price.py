# -*- coding: utf-8 -*-
"""분기말 '비수정' 종가 수집 → 수정주가 소급계수 C_true(분기말).

왜
  일봉(siseJson)은 수정주가, DART 주식수(NI/EPS)는 그 당시 실제 주식수다.
  시가총액 = 수정주가 × 실제주식수 × C,  C = 실제종가 / 수정종가.
  EPS 소급수정으로 C 를 추정하는 방법은 검증(validate_shares.py)에서
  실제 분할 관측의 35%만 맞혔다. 그래서 C 를 직접 잰다.

어떻게 (호출 절약)
  · 매년 12월 말에 1회씩 조회 → 연간 C 가 변하지 않으면 그 해 분기들도 같은 값.
  · 변했으면 그 해의 3·6·9월 말을 추가 조회.
  API: m.stock.naver.com/api/stock/{code}/trend?pageSize=1&bizdate=다음날
       → bizdate '이전' 마지막 거래일의 실제 종가.
  상장폐지 종목은 응답이 없을 수 있다 → 그 회사는 EPS 기반 C 로 대체(build 단계).

산출: data/interim/actual_close_q.parquet  (code, qend, bizdate, actual)
  중간 저장 data/raw/actual_close/{code}.json — 끊겨도 이어받는다.
"""
import os, sys, json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import get, INTERIM, DATA, RAW_D

CACHE = os.path.join(DATA, "raw", "actual_close")
YEARS = range(2015, 2027)


def qend(y, q):
    return {1: f"{y}-03-31", 2: f"{y}-06-30", 3: f"{y}-09-30", 4: f"{y}-12-31"}[q]


def actual(code, date):
    nxt = (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime("%Y%m%d")
    r = get(f"https://m.stock.naver.com/api/stock/{code}/trend",
            params={"pageSize": 1, "bizdate": nxt},
            headers={"Referer": "https://m.stock.naver.com/"})
    j = r.json()
    if not j:
        return None
    return j[0]["bizdate"], float(j[0]["closePrice"].replace(",", ""))


def one(code, adj):
    """adj: 이 회사의 수정 종가 Series(date index)."""
    p = os.path.join(CACHE, f"{code}.json")
    if os.path.exists(p):
        return
    out = {}

    def probe(date):
        if date in out:
            return out[date]
        if pd.Timestamp(date) < adj.index.min() or pd.Timestamp(date) > pd.Timestamp.today():
            out[date] = None
            return None
        try:
            a = actual(code, date)
        except Exception:
            a = None
        if a is None:
            out[date] = None
            return None
        bd = pd.Timestamp(a[0])
        if bd not in adj.index or adj[bd] <= 0:
            out[date] = None
            return None
        out[date] = (a[0], a[1], a[1] / adj[bd])
        return out[date]

    prev = None
    for y in YEARS:
        cur = probe(qend(y, 4)) if y < 2026 else probe(qend(y, 2))
        c_now = cur[2] if cur else None
        if c_now is None or prev is None or abs(c_now / prev - 1) > 0.01:
            for q in (1, 2, 3):
                if y == 2026 and q > 2:
                    break
                probe(qend(y, q))
        if c_now is not None:
            prev = c_now
    json.dump({k: v for k, v in out.items() if v}, open(p, "w"))


def main():
    os.makedirs(CACHE, exist_ok=True)
    w = pd.read_parquet(os.path.join(INTERIM, "fund_q.parquet"), columns=["code"])
    d = pd.concat([pd.read_parquet(os.path.join(RAW_D, f), columns=["code", "date", "close"])
                   for f in ("daily_long.parquet", "delisted_full.parquet")])
    d = d[d["close"] > 0].drop_duplicates(["code", "date"])
    codes = sorted(set(w["code"]) & set(d["code"]))
    todo = [c for c in codes if not os.path.exists(os.path.join(CACHE, f"{c}.json"))]
    print(f"대상 {len(codes)}사, 남은 {len(todo)}사")
    g = {c: x.set_index("date")["close"].sort_index() for c, x in d[d["code"].isin(todo)].groupby("code")}

    done = [0]

    def run(c):
        one(c, g[c])
        done[0] += 1
        if done[0] % 100 == 0:
            print(f"  {done[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(run, todo))

    rows = []
    for c in codes:
        p = os.path.join(CACHE, f"{c}.json")
        if not os.path.exists(p):
            continue
        for k, v in json.load(open(p)).items():
            rows.append((c, k, v[0], v[1], v[2]))
    r = pd.DataFrame(rows, columns=["code", "qend", "bizdate", "actual", "C_true"])
    r.to_parquet(os.path.join(INTERIM, "actual_close_q.parquet"), index=False)
    print(f"저장 {len(r):,}행 / {r['code'].nunique()}사")


if __name__ == "__main__":
    main()
