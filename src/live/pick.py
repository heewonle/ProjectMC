# -*- coding: utf-8 -*-
"""실시간 후보 선정 — 백테스트 panel()과 동일한 규칙을 장중에 재현한다.

매매일(휴장 2일 이상 직전 거래일) 15:00~15:20 사이에 실행한다.
증권사 API 없이 동작한다. 네이버 시가총액 API의 accumulatedTradingValue가
장중 실시간으로 갱신되므로 이것을 '당일 거래대금'으로 쓴다.

백테스트와 맞추는 지점
  · RVOL = 당일 거래대금 / 직전 20거래일 평균 거래대금   (run_regime.RVOL_WIN)
  · 필터 : 현재가 >= 1,000 / 당일 거래대금 >= 10억 / 20일평균 >= 3억
  · 20거래일 구간이 34일을 넘으면 제외 (거래정지 등 비정상)
  · 상한가 마감 예상 종목 제외 (동시호가에서 매수 체결 불가)
  · RVOL 내림차순 상위 N

주의: 15:20 시점의 거래대금은 종가 동시호가(15:20~15:30) 체결분을 포함하지
않는다. 백테스트는 당일 전체 거래대금을 썼다. 이 차이가 순위를 얼마나
바꾸는지가 이 검증의 측정 대상 중 하나다(§선정 재현성).
"""
import os, sys, json, datetime as _dt
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get, INTERIM, RESULTS
import source
from frictions import tick_size, limit_up
from run_regime import RVOL_WIN, MIN_PRICE, MIN_VAL, MIN_VALMA
from engine import TAX, FEE_BUY, FEE_SELL
import krx_calendar as cal

LIVE = source.LIVE
URL = "https://m.stock.naver.com/api/stocks/marketValue/{}"
INIT_CASH = 100_000
SLOTS = 3
SLIP = 0.0005          # 백테스트 잔여마찰 가정 (§5.5) — 이 값의 검증이 목적이다


AUCTION_START = (15, 20)      # 종가 동시호가 시작


KST = _dt.timezone(_dt.timedelta(hours=9))


def classify(asof, today, run_at=None):
    """기록의 검정 적격성을 판정한다.

    동시호가(15:20) 포함 여부를 가르는 것은 '우리가 언제 받아왔는가'(run_at)다.
    네이버 localTradedAt 의 의미에 기대면, 그 필드가 예상과 다르게 동작할 때
    유일한 표본이 조용히 제외된다. 그래서 시간 게이트는 우리 시계로 건다.
    asof 는 '받아온 자료가 실제로 오늘 것인가'(데이터 지연) 확인에만 쓴다.

    run_at 이 없으면 asof 만으로 판정한다(과거 기록 호환).
    """
    def _hm(s):
        try:
            return int(s[11:13]), int(s[14:16])
        except (ValueError, TypeError, IndexError):
            return None

    if run_at is not None:
        r = run_at if isinstance(run_at, str) else run_at.isoformat()
        if len(r) < 16 or _hm(r) is None:
            return "unknown"
        if r[:10] != today:
            return "stale"              # 매매일이 아닌 날에 돌렸다
        if _hm(r) >= AUCTION_START:
            return "late"               # 동시호가 이후에 받아왔다
        if not asof or len(asof) < 10 or asof[:10] != today:
            return "stale"              # 받아온 자료가 오늘 것이 아니다
        return "realtime"

    if not asof or len(asof) < 16 or _hm(asof) is None:
        return "unknown"
    if asof[:10] != today:
        return "stale"
    return "realtime" if _hm(asof) < AUCTION_START else "late"


def lag_minutes(asof, run_at):
    """받아온 자료가 얼마나 뒤처져 있는가 (분). 판정 못 하면 None."""
    try:
        a = _dt.datetime.fromisoformat(asof)
        r = run_at if not isinstance(run_at, str) else _dt.datetime.fromisoformat(run_at)
        return (r - a).total_seconds() / 60
    except (ValueError, TypeError):
        return None


def snapshot(market, page_size=100):
    """네이버 시가총액 API 전수 스냅샷. 장중 실시간 거래대금을 준다.

    시가총액 순 페이지라 장중에 순위가 움직이면 페이지 경계에서 종목이 빠지거나 겹친다
    (2026-10-02 15:10 수동 선정 3위 097800 이 15:12 봇 선정에서 사라졌다). 종목코드로 합치고,
    totalCount 에 못 미치면 다시 훑어 빠진 종목을 채운다.
    """
    seen, total, passes = {}, 0, 0
    while passes < 3:
        passes += 1
        page = 1
        while True:
            j = get(URL.format(market), params={"page": page, "pageSize": page_size}).json()
            st = j.get("stocks") or []
            for s in st:
                seen[str(s.get("itemCode"))] = s      # 나중 값(더 최근)으로 덮는다
            total = int(j.get("totalCount") or 0)
            if not st or page * page_size >= total or page > 60:
                break
            page += 1
        if len(seen) >= total:
            break
    rows = list(seen.values())
    df = pd.DataFrame(rows)
    num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce")
    out = pd.DataFrame({
        "code": df["itemCode"].astype(str).str.zfill(6),
        "name": df["stockName"],
        "market": market,
        "price": num(df["closePrice"]),
        "volume": num(df["accumulatedTradingVolume"]),
        "val": num(df["accumulatedTradingValue"]) * 1e6,   # 백만원 -> 원
    })
    out["asof"] = df["localTradedAt"].iloc[0] if "localTradedAt" in df else None
    out["status"] = j.get("marketStatus")
    return out


def baseline(asof_date):
    """직전 20거래일 평균 거래대금 + 전일종가. 로컬 일봉이 D-1까지여야 한다."""
    last = source.last_date()
    prev = None
    x = asof_date - _dt.timedelta(days=1)
    for _ in range(15):
        if cal.is_trading_day(x):
            prev = x
            break
        x -= _dt.timedelta(days=1)
    d = source.recent(prev, lookback_days=90)
    g = d.groupby("code", sort=False)
    tail = g.tail(RVOL_WIN).copy()
    tail["v"] = tail["close"] * tail["volume"]
    agg = tail.groupby("code").agg(val_ma=("v", "mean"), n=("v", "size"),
                                   first_d=("date", "min"), last_d=("date", "max"))
    agg["p_close"] = g["close"].last()
    agg["span"] = (agg["last_d"] - agg["first_d"]).dt.days
    return agg.reset_index(), last, prev


def select(topn=20, slots=SLOTS, cash=INIT_CASH, today=None):
    today = today or _dt.date.today()
    is_sig, ndays, nxt = cal.signal(today)
    base, data_last, prev = baseline(today)

    snap = pd.concat([snapshot("KOSPI"), snapshot("KOSDAQ")], ignore_index=True)
    run_at = _dt.datetime.now(KST).replace(microsecond=0)   # 우리가 받아온 시각
    m = snap.merge(base, on="code", how="inner")
    m["rvol"] = m["val"] / m["val_ma"]
    ok = (m["price"] >= MIN_PRICE) & (m["val"] >= MIN_VAL) & \
         (m["val_ma"] >= MIN_VALMA) & (m["n"] == RVOL_WIN) & (m["span"] <= 34)
    c = m[ok].copy()
    c["limit_up"] = limit_up(c["p_close"].values, c["price"].values,
                             np.array([np.datetime64(today)] * len(c)), "KOSPI")
    c["ret_today"] = c["price"] / c["p_close"] - 1
    c = c.sort_values("rvol", ascending=False)
    c["rank_all"] = np.arange(1, len(c) + 1)
    pool = c[~c["limit_up"]].head(topn).copy()
    pool["rank"] = np.arange(1, len(pool) + 1)

    # 10만원 정수주 배분 (백테스트 cash_sim과 동일: 슬롯당 균등, 정수주)
    per = cash / slots
    pool["qty"] = 0
    used = 0
    for i in pool.index:
        if used >= slots:
            break
        bp = pool.at[i, "price"] * (1 + SLIP) * (1 + FEE_BUY)   # cash_sim과 동일
        q = int(per // bp)
        if q < 1:
            continue
        pool.at[i, "qty"] = q
        used += 1
    pool["order_krw"] = pool["qty"] * pool["price"]
    asof = snap["asof"].iloc[0]
    return pool, c, dict(today=str(today), is_signal=bool(is_sig), closure_days=int(ndays),
                         resume=str(nxt) if nxt else None, data_last=str(data_last),
                         prev_trading=str(prev), asof=asof,
                         run_at=run_at.isoformat(), lag_min=lag_minutes(asof, run_at),
                         status=snap["status"].iloc[0], pool_n=int(len(c)))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mode = "live" if "--live" in sys.argv else "paper"
    today = _dt.date.fromisoformat(args[0]) if args else _dt.date.today()
    pool, allc, meta = select(today=today)
    meta["mode"] = mode
    # 출처를 레코드에 박아둔다. 폴더 위치로 구분하면 옮기는 순간 섞인다.
    #   realtime     = 매매일 장중, 종가 동시호가(15:20) 전에 선정 — 검정 표본
    #   late         = 같은 날이지만 15:20 이후. 거래대금에 동시호가 체결분이 섞여
    #                  백테스트가 쓰는 "당일 전체 거래대금"과 같아진다. 그러면
    #                  T2가 자명하게 1.00이 나와 재현성을 측정한 게 아니게 된다.
    #   stale        = 스냅샷이 매매일이 아님
    #   reconstructed= 과거 데이터로 사후 재구성 (배관 점검용)
    meta["source"] = classify(meta.get("asof"), meta["today"], meta.get("run_at"))
    pd.set_option("display.width", 200, "display.unicode.east_asian_width", True)

    lag = meta.get("lag_min")
    print("=" * 78)
    print(f"■ 실시간 선정  {meta['today']}  "
          f"[{'실전' if meta['mode']=='live' else '모의'}/{meta['source']}]")
    print("=" * 78)
    print(f"  수집 시각   : {meta['run_at'][11:19]} (KST)")
    print(f"  자료 시각   : {meta['asof']} / {meta['status']}"
          + (f"  — 지연 {lag:,.0f}분" if lag is not None else ""))
    print(f"  매매일 여부 : {'예' if meta['is_signal'] else '아니오'}  "
          f"(휴장 {meta['closure_days']}일 → 재개 {meta['resume']})")
    print(f"  로컬 일봉   : ~{meta['data_last']}   기준 전일: {meta['prev_trading']}")
    # 부족한 경우만 경고한다. 오늘 봉이 이미 들어와 있는 것(data_last > prev)은
    # 문제가 아니다 — baseline() 이 prev 까지로 잘라 쓰므로 RVOL 은 영향받지 않는다.
    # '같지 않으면 경고'로 두면 장 마감 후 갱신한 날 허위 경고가 뜬다.
    if meta["data_last"] < meta["prev_trading"]:
        print(f"  !! 로컬 일봉이 {meta['data_last']}까지뿐이다 "
              f"(기준 전일 {meta['prev_trading']}). python src/live/refresh.py 후 재실행.")
    if meta["source"] == "stale":
        if meta["run_at"][:10] != meta["today"]:
            print(f"  !! 매매일({meta['today']})이 아닌 날({meta['run_at'][:10]})에 돌렸다.")
        else:
            print(f"  !! 받아온 자료가 오늘 것이 아니다 ({str(meta['asof'])[:10]}). "
                  f"장이 열렸는지, 시세가 갱신되는지 확인할 것.")
    elif meta["source"] == "late":
        print(f"  !! 15:20 이후({meta['run_at'][11:16]}) 수집이다. 거래대금에 "
              f"종가 동시호가가 섞여 T2(선정 재현성) 표본으로 쓸 수 없다.")
    elif meta["source"] == "unknown":
        print("  !! 수집 시각을 읽을 수 없다. 검정 표본에서 제외된다.")
    elif lag is not None and lag > 15:
        print(f"  !! 자료가 {lag:,.0f}분 뒤처져 있다. 실시간 거래대금이 아닐 수 있다.")
    print(f"  필터 통과   : {meta['pool_n']:,}종목\n")

    cols = ["rank", "code", "name", "market", "price", "ret_today", "rvol",
            "val", "val_ma", "qty", "order_krw"]
    v = pool[cols].copy()
    v["val"] = (v["val"] / 1e8).round(0)
    v["val_ma"] = (v["val_ma"] / 1e8).round(0)
    v["ret_today"] = (v["ret_today"] * 100).round(2)
    v["rvol"] = v["rvol"].round(2)
    print(v.head(10).to_string(index=False))
    buy = pool[pool["qty"] > 0]
    print(f"\n  매수 대상 {len(buy)}종목 / 주문금액 합계 {buy['order_krw'].sum():,.0f}원 "
          f"(가용 {INIT_CASH:,}원)")
    if len(allc[allc['limit_up']].head(20)):
        lu = allc[allc["limit_up"]].head(20)
        print(f"  상한가 추정 제외: {len(lu)}종목 " + ", ".join(lu['name'].head(5)))

    tag = meta["today"].replace("-", "")
    pool.to_csv(os.path.join(LIVE, f"select_{tag}.csv"), index=False, encoding="utf-8-sig")
    json.dump(meta, open(os.path.join(LIVE, f"select_{tag}.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  저장: {os.path.join(LIVE, f'select_{tag}.csv')}")
    return pool


if __name__ == "__main__":
    main()
