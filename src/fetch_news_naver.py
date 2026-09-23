# -*- coding: utf-8 -*-
"""네이버 종목뉴스 수집 — 키 없이, **분 단위 발행시각**으로. 단 앞으로만.

왜 이렇게 되었나
  뉴스 건수를 장중 신호로 쓰려면 '몇 시에 났는가'가 필요하다. 조사 결과:

  | 경로 | 과거 | 시각 | 건수 | 판정 |
  |---|---|---|---|---|
  | 네이버 m.stock API | 당일치만 | **분 단위 진짜** | 정확 | 전진수집만 |
  | 구글 뉴스 RSS | 열림 | **가짜**(전부 07시) | 100에서 잘림 | 사용 불가 |
  | 네이버 뉴스 검색 | 열림 | - | 봇 차단 | 사용 불가 |
  | 네이버 금융 뉴스 | - | - | HTTP 410 | 폐쇄 |

  구글 RSS 는 2025-03-13 하루치 76건이 **전부 07:00 GMT** 로 찍힌다. 구글이
  오래된 기사의 시각을 날짜 단위로 뭉갠 것이다. 그걸로 09:00~10:00 창을
  만들면 시각을 지어내는 셈이다. 그래서 과거 뉴스는 포기하고 앞으로만 모은다.

수집 방식
  하루 두 번 돌린다.
    10:00 — 그 시점까지의 뉴스 (장중 신호로 쓸 수 있는 것)
    15:40 — 종가 이후까지 (당일 전체, 사후 분석용)
  **collected_at 을 반드시 남긴다.** '언제 알 수 있었는가'가 이 데이터의
  전부이므로, 수집시각이 없으면 나중에 룩어헤드를 증명할 수도 반증할 수도 없다.

  종목당 1~3요청(pageSize=50, 당일치까지 내려가면 중단). 유동성 상위 800종목이면
  하루 1,000~2,000요청 정도다.
"""
import os, sys, json, time, datetime as _dt
import urllib.request as ureq, ssl
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA

OUT = os.path.join(DATA, "raw", "news")
# pageSize 는 50 이 상한이다. 100 을 넣으면 HTTP 400 이 난다.
API = "https://m.stock.naver.com/api/news/stock/{code}?pageSize=50&page={page}"
MAX_PAGE = 6          # 일상 수집: 당일치면 충분하다
DEEP_PAGE = 40        # 소급 수집(--deep): 풀이 소진될 때까지

# API 풀은 종목당 **약 369건이 상한**이다(실측). 그래서 소급 깊이가 종목마다
# 다르다 — 삼성전자는 하루, 뉴스가 드문 종목은 1년 넘게 내려간다.
#
# 이 상한이 분석에 주는 뜻이 중요하다. 풀은 '최근 369건'이므로
# **최古 기사일 다음날부터 오늘까지는 누락이 없다.** 그 이전만 잘렸다.
# 따라서 종목별로 (최古일, 오늘] 구간의 건수는 그대로 신뢰할 수 있고,
# 최古일 당일만 부분집계라 버려야 한다.
#
# 대신 패널이 **불균형**해진다. 과거로 갈수록 남는 종목이 뉴스가 드문
# 종목 쪽으로 쏠린다. 단면 순위로 쓰면 그날 존재하는 종목 안에서는
# 유효하지만, 유니버스 자체가 저관심 종목으로 좁아진다는 점을 명시해야 한다.
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124 Safari/537.36")
PAUSE = 0.25
KST = _dt.timezone(_dt.timedelta(hours=9))
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE


def fetch(code, page=1, retries=3):
    for a in range(retries):
        try:
            r = ureq.Request(API.format(code=code, page=page), headers={
                "User-Agent": UA, "Referer": "https://m.stock.naver.com/"})
            with ureq.urlopen(r, timeout=20, context=CTX) as f:
                return json.loads(f.read().decode("utf-8"))
        except Exception as e:
            if a == retries - 1:
                raise
            time.sleep(1.5 ** a)


def universe(top=800):
    """유동성 상위 종목. 장중 신호 연구의 후보군과 같은 기준."""
    from run_regime import load_clean, RVOL_WIN, MIN_PRICE, MIN_VALMA
    d = load_clean().sort_values(["code", "date"])
    last = d["date"].max()
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean())
    x = d[d["date"] == last]
    x = x[(x["close"] >= MIN_PRICE) & (x["val_ma"] >= MIN_VALMA)]
    return list(x.nlargest(top, "val_ma")["code"].astype(str).str.zfill(6))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT, exist_ok=True)
    now = _dt.datetime.now(KST)
    deep = "--deep" in sys.argv
    args = [a for a in sys.argv[1:] if a.isdigit()]
    codes = universe(int(args[0]) if args else 800)
    print(f"■ 네이버 종목뉴스 수집  {now:%Y-%m-%d %H:%M} KST  대상 {len(codes)}종목"
          f"{'  [소급 모드]' if deep else ''}")

    rows, fails = [], []
    for i, c in enumerate(codes, 1):
        try:
            got = 0
            for pg in range(1, (DEEP_PAGE if deep else MAX_PAGE) + 1):
                d = fetch(c, pg)
                items = [it for grp in d for it in grp.get("items", [])]
                if not items:
                    break
                got += len(items)
                for it in items:
                    rows.append(dict(code=c, datetime=it.get("datetime"),
                                     article=f"{it.get('officeId')}/{it.get('articleId')}",
                                     office=it.get("officeName"),
                                     title=it.get("titleFull") or it.get("title")))
                # 일상 수집은 당일치만 필요하다. 소급(--deep)은 풀이 빌 때까지.
                if not deep:
                    oldest = min((it.get("datetime") or "9" * 12) for it in items)
                    if oldest[:8] < now.strftime("%Y%m%d"):
                        break
                time.sleep(PAUSE)
            if got == 0:
                fails.append(dict(code=c, error="0건"))
        except Exception as e:
            fails.append(dict(code=c, error=f"{type(e).__name__}: {e}"))
        if i % 100 == 0 or i == len(codes):
            print(f"  {i}/{len(codes)}  누적 {len(rows):,}건  실패 {len(fails)}")
        time.sleep(PAUSE)

    if fails:
        json.dump(fails, open(os.path.join(OUT, "news_fails.json"), "w",
                              encoding="utf-8"), ensure_ascii=False, indent=1)
    if not rows:
        print(f"수집 0건. 실패 {len(fails)}종목 — news_fails.json 확인.")
        if fails:
            print("  첫 실패:", fails[0])
        return
    n = pd.DataFrame(rows)
    n["collected_at"] = now.strftime("%Y-%m-%d %H:%M:%S")
    n = n[n["datetime"].notna()]
    n["dt"] = pd.to_datetime(n["datetime"], format="%Y%m%d%H%M", errors="coerce")
    n = n.dropna(subset=["dt"])

    pq = os.path.join(OUT, "naver_news.parquet")
    if os.path.exists(pq):
        old = pd.read_parquet(pq)
        n = pd.concat([old, n], ignore_index=True)
    # 같은 기사를 여러 번 받아도 **최초 수집시각**을 남긴다
    n = n.sort_values("collected_at").drop_duplicates(subset=["code", "article"],
                                                      keep="first")
    n.to_parquet(pq, index=False)
    json.dump(fails, open(os.path.join(OUT, "news_fails.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=1)

    today = n[n["dt"].dt.date == now.date()]
    print(f"\n저장 {pq}")
    print(f"  누적 {len(n):,}건 / {n['code'].nunique():,}종목 / "
          f"{n['dt'].min():%Y-%m-%d} ~ {n['dt'].max():%Y-%m-%d}")
    print(f"  이번 수집분 중 당일 기사 {len(today):,}건 "
          f"(종목당 {len(today)/max(len(codes),1):.1f}건)")
    if len(today):
        hh = today["dt"].dt.hour
        print(f"  당일 기사 시각: 09시 이전 {(hh<9).mean():.1%} / "
              f"09~10시 {((hh>=9)&(hh<10)).mean():.1%} / "
              f"10~15시 {((hh>=10)&(hh<15)).mean():.1%} / "
              f"15시 이후 {(hh>=15).mean():.1%}")
    if fails:
        print(f"!! 실패 {len(fails)}종목 — news_fails.json 확인. "
              f"조용히 넘기면 '뉴스 없음'으로 잘못 집계된다.")


if __name__ == "__main__":
    main()
