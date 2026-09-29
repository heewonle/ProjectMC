# -*- coding: utf-8 -*-
"""투자자별 순매수 수집 — 개인·기관·외국인 (§9-2).

§9-2 는 "KRX 가 막혀 있어 유료 벤더나 증권사 API 필요"라고 적고 있었다.
**틀렸다.** 네이버 m.stock 이 키 없이 준다.

    GET https://m.stock.naver.com/api/stock/{code}/trend
        ?page=1&pageSize=50[&bizdate=YYYYMMDD]
    헤더 Referer: https://m.stock.naver.com/

주는 것 (거래일별)
    foreignerPureBuyQuant    외국인 순매수 수량
    organPureBuyQuant        기관 순매수 수량
    individualPureBuyQuant   개인 순매수 수량
    foreignerHoldRatio       외국인 지분율
    closePrice, accumulatedTradingVolume

페이지네이션 — 실측으로 알아낸 것
    · pageSize 상한은 **50**. 100 이상은 HTTP 400.
    · page 파라미터는 **무시된다**. 2든 20이든 같은 최근 50일이 온다.
    · **bizdate 가 커서다.** 그 날짜 **이전** 구간을 준다. 가장 오래된
      날짜를 다음 bizdate 로 넣으면 끊김 없이 이어진다.
      삼성전자 실측: 12회 호출로 600거래일(2024-04~2026-09), 누락 0.

왜 필요한가
    §6.2 의 인과 구조는 '휴장은 기존 추세를 증폭한다'까지 밝혔지만
    **재개일 시초에 누가 사는가**는 답하지 못했다. 개인 비중 가설
    (ProjectXM)도 시장 간 비교로만 검정했고 종목 수준에서는 못 봤다.
    이 데이터가 그 구멍을 메운다.

주의 — 순매수는 **수량**이다
    금액이 아니라 주식 수다. 종목 간 비교에는 유통주식수나 거래량으로
    정규화해야 한다. 그냥 더하면 저가 대량주가 지배한다.
"""
import os, sys, json, time, datetime as _dt
import urllib.request as ureq, ssl
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA

OUT = os.path.join(DATA, "raw", "flows")
API = ("https://m.stock.naver.com/api/stock/{code}/trend"
       "?page=1&pageSize=50{cur}")
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124 Safari/537.36")
PAUSE = 0.15
MAX_HOPS = 30          # 50일 x 30 = 1,500거래일 ≈ 6년
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

NUM = ("foreignerPureBuyQuant", "organPureBuyQuant", "individualPureBuyQuant",
       "closePrice", "accumulatedTradingVolume")


def _num(v):
    if v is None:
        return np.nan
    s = str(v).replace(",", "").replace("+", "").replace("%", "").strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


def fetch_one(code, since, retries=3):
    """since(YYYYMMDD) 이전으로는 안 간다. 커서를 이어 과거로 내려간다."""
    rows, cur, seen = [], "", set()
    for _ in range(MAX_HOPS):
        url = API.format(code=code, cur=cur)
        d = None
        for a in range(retries):
            try:
                r = ureq.Request(url, headers={
                    "User-Agent": UA, "Referer": "https://m.stock.naver.com/"})
                with ureq.urlopen(r, timeout=20, context=CTX) as f:
                    d = json.loads(f.read().decode("utf-8"))
                break
            except Exception:
                if a == retries - 1:
                    d = None
                else:
                    time.sleep(1.5 ** a)
        if not d:
            break
        ds = sorted(x.get("bizdate", "") for x in d)
        if not ds or not (set(ds) - seen):      # 더 못 내려간다
            break
        seen |= set(ds)
        rows.extend(d)
        if ds[0] <= since:
            break
        cur = f"&bizdate={ds[0]}"
        time.sleep(PAUSE)
    if not rows:
        return None
    t = pd.DataFrame(rows).drop_duplicates(subset=["bizdate"])
    t["code"] = code
    t["date"] = pd.to_datetime(t["bizdate"], format="%Y%m%d")
    for c in NUM:
        if c in t:
            t[c] = t[c].map(_num)
    t["frgn_ratio"] = t.get("foreignerHoldRatio", pd.Series(dtype=object)).map(_num)
    keep = ["code", "date"] + [c for c in NUM if c in t] + ["frgn_ratio"]
    return t[keep][t["date"] >= pd.to_datetime(since)]


def universe(top=None):
    """휴장 프리미엄 후보가 될 수 있는 종목 — 유동성 상위."""
    from run_regime import load_clean, RVOL_WIN, MIN_PRICE, MIN_VALMA
    d = load_clean()
    d = d[d["date"] >= "2024-01-01"].sort_values(["code", "date"])
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean())
    d["rvol"] = d["val"] / d["val_ma"]
    r1 = d.groupby("date")["val"].rank(ascending=False, method="first")
    r2 = d.groupby("date")["rvol"].rank(ascending=False, method="first")
    c = sorted(set(d.loc[(r1 <= 50) | (r2 <= 50), "code"].astype(str)))
    return c[:top] if top else c


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    since = a[0].replace("-", "") if a else "20240101"
    top = int(a[1]) if len(a) > 1 else None
    os.makedirs(OUT, exist_ok=True)
    codes = universe(top)
    print(f"■ 투자자별 순매수 수집  {since} 이후  대상 {len(codes):,}종목")
    print(f"  예상 호출 {len(codes)*3:,}~{len(codes)*15:,}회 "
          f"(종목당 50일 단위로 커서 이동)")

    pq = os.path.join(OUT, "flows.parquet")
    have = set()
    if os.path.exists(pq):
        old = pd.read_parquet(pq, columns=["code"])
        have = set(old["code"].astype(str).unique())
        print(f"  기존 {len(have):,}종목 — 없는 것만 받는다")
    todo = [c for c in codes if c not in have]
    print(f"  수집 {len(todo):,}종목")

    out, fail = [], []
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(fetch_one, c, since): c for c in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                d = f.result()
                out.append(d) if d is not None and len(d) else fail.append(futs[f])
            except Exception:
                fail.append(futs[f])
            if i % 100 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  확보 {len(out)}  실패 {len(fail)}",
                      flush=True)
    if not out:
        print("수집 0건.")
        return 1
    n = pd.concat(out, ignore_index=True)
    if os.path.exists(pq):
        n = pd.concat([pd.read_parquet(pq), n], ignore_index=True)
    n = n.drop_duplicates(subset=["code", "date"]).sort_values(["code", "date"])
    n.to_parquet(pq, index=False)
    json.dump(fail, open(os.path.join(OUT, "flow_fails.json"), "w"))

    print(f"\n저장 {pq}")
    print(f"  {len(n):,}행 / {n['code'].nunique():,}종목 / "
          f"{n['date'].min().date()} ~ {n['date'].max().date()}")
    print(f"  종목당 거래일 중앙 {n.groupby('code').size().median():.0f}일")
    if fail:
        print(f"!! 실패 {len(fail)}종목 — flow_fails.json 확인")
    # 합이 0에 가까운가 (개인+기관+외국인 ≈ 0 이어야 한다)
    s = (n["individualPureBuyQuant"] + n["organPureBuyQuant"]
         + n["foreignerPureBuyQuant"])
    rel = (s.abs() / n["accumulatedTradingVolume"].replace(0, np.nan)).dropna()
    print(f"  **정합성**: 개인+기관+외국인 합 / 거래량 = 중앙 {rel.median():.4f}, "
          f"90%p {rel.quantile(.9):.4f}")
    print("    (세 주체가 전부가 아니라 기타법인 등이 있어 0 은 아니다. "
          "다만 거래량 대비 크면 수집 오류를 의심할 것)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
