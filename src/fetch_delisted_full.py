# -*- coding: utf-8 -*-
"""2015~2023 상장폐지 종목 전수 수집 — 생존편향 잔여분 제거 (§9-6).

왜 지금인가
  §5.8 에서 장기 팩터 12종을 재면서 상폐 보정 구간(2024~)과 전체 기간의
  **부호가 12종 중 6종 뒤집혔다.** 12개월 모멘텀 -1.682% -> +0.985%,
  3년 장기반전 -0.973% -> +0.754%. 기존 §9 에는 '결론은 바뀌지 않을 것'이라
  적혀 있었는데 **그 판단이 틀렸다.** 팩터 연구에서는 결론을 가른다.

막혀 있던 것이 뚫렸다
  기존 `fetch_delisted.py` 주석은 "KIND는 JS 기반 anti-bot 때문에 requests로는
  표 내용을 주지 않는다(브라우저 필요)"고 적고 있었고, 그래서 2024~2026 분
  84종목만 손으로 모아 뒀다. **그게 더는 사실이 아니다.**

    corpList.do?method=download&searchType=1   -> 4,671행 (현재 + 상폐)
    corpList.do?method=download&searchType=13  -> 2,799행 (현재 상장분만)
    차집합 1,872종목 = 상장폐지·합병·이전상장분

  네이버 siseJson 은 상폐 종목의 과거 일봉을 계속 준다. 데이터가 상폐일에
  정확히 끊긴다(경남기업 2015-04-14, KB손해보험 2017-07-20 실측).

**한계를 분명히 한다.**
  KIND 목록에는 상폐 **사유**가 없다. 부실 상폐와 합병·이전상장이 섞여 있다.
  둘은 성격이 다르다 — 합병은 보통 프리미엄에 이뤄지고 이전상장은 계속
  거래된다. 이들을 '실패'로 세면 반대 방향 편향이 생긴다.

  여기서는 **마지막 거래일 종가까지의 수익률**을 쓴다. 학계의 표준 처리이고,
  합병에는 타당하지만 부실 상폐에는 낙관적이다(정리매매 후 실제 회수액은
  마지막 종가보다 낮은 경우가 많다). 따라서 이 보정은 편향을 **줄이지만
  완전히 없애지는 못한다.** 남는 편향의 방향은 여전히 '수익률 과대'다.

  이전상장(코넥스->코스닥 등)으로 코드가 바뀐 경우는 같은 회사가 두 번
  세어질 수 있다. 회사명 중복으로 걸러낸다.
"""
import os, sys, json, io as _io
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request as ureq, ssl
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get, INTERIM, RAW_D, DATA

EXT = os.path.join(DATA, "external")
CORP = "https://kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType={st}"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124 Safari/537.36")
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

import re
ROW = re.compile(r'\["?(\d{8})"?,\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),'
                 r'\s*(\d+),\s*([\d.\-]+)\]')


def corp_list(st):
    r = ureq.Request(CORP.format(st=st),
                     headers={"User-Agent": UA, "Referer": "https://kind.krx.co.kr/"})
    with ureq.urlopen(r, timeout=90, context=CTX) as f:
        t = f.read().decode("euc-kr")
    d = pd.read_html(_io.StringIO(t), converters={"종목코드": str})[0]
    d["종목코드"] = d["종목코드"].astype(str).str.strip().str.zfill(6)
    d["회사명"] = d["회사명"].astype(str).str.strip()
    return d


def delisted_codes():
    """상폐분 = (전체) - (현재 상장)."""
    a, b = corp_list(1), corp_list(13)
    cur = set(b["종목코드"])
    x = a[~a["종목코드"].isin(cur)].copy()
    # 이전상장 등으로 같은 회사가 두 코드를 갖는 경우 — 현재 상장분에 같은
    # 회사명이 있으면 '사라진 회사'가 아니다. 생존편향의 원인이 아니므로 뺀다.
    live_names = set(b["회사명"])
    x["현재상장_동명"] = x["회사명"].isin(live_names)
    return a, b, x


def daily(code, start="20150101", end="20261231"):
    r = get("https://api.finance.naver.com/siseJson.naver",
            params={"symbol": code, "requestType": 1, "startTime": start,
                    "endTime": end, "timeframe": "day"})
    rows = ROW.findall(r.text)
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close",
                                     "volume", "frgn"])
    for c in ("open", "high", "low", "close", "volume", "frgn"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["code"] = code
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200, "display.unicode.east_asian_width", True)
    a, b, x = delisted_codes()
    print(f"■ KIND 상장법인 목록")
    print(f"  전체(searchType=1)  {len(a):,}종목")
    print(f"  현재상장(=13)       {len(b):,}종목")
    print(f"  차집합=상폐분        {len(x):,}종목 "
          f"(그중 현재 동명 상장사 있음 {int(x['현재상장_동명'].sum())}종목 — 제외)")
    tgt = x[~x["현재상장_동명"]].copy()
    print(f"  수집 대상            {len(tgt):,}종목")
    os.makedirs(EXT, exist_ok=True)
    tgt[["회사명", "시장구분", "종목코드", "상장일"]].to_csv(
        os.path.join(EXT, "delisted_all_kind.csv"), index=False, encoding="utf-8-sig")

    codes = list(tgt["종목코드"])
    if "--list-only" in sys.argv:
        print("  목록만 저장하고 끝낸다 (--list-only)")
        return 0

    print(f"\n일봉 수집 (2015~) — {len(codes):,}종목")
    out, fail, empty = [], [], []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(daily, c): c for c in codes}
        for i, f in enumerate(as_completed(futs), 1):
            c = futs[f]
            try:
                d = f.result()
                if d is not None and len(d):
                    out.append(d)
                else:
                    empty.append(c)
            except Exception:
                fail.append(c)
            if i % 300 == 0 or i == len(codes):
                print(f"  {i}/{len(codes)}  확보 {len(out)}  "
                      f"데이터없음 {len(empty)}  실패 {len(fail)}", flush=True)
    if not out:
        print("수집 0건.")
        return 1
    df = pd.concat(out, ignore_index=True).sort_values(["code", "date"])
    p = os.path.join(RAW_D, "delisted_full.parquet")
    df.to_parquet(p, index=False)

    last = df.groupby("code")["date"].max()
    yr = last.dt.year.value_counts().sort_index()
    print(f"\n저장 {p}")
    print(f"  {df['code'].nunique():,}종목 / {len(df):,}행 / "
          f"{df['date'].min().date()} ~ {df['date'].max().date()}")
    print(f"  데이터없음 {len(empty)}종목 (대부분 2015년 이전 상폐), 실패 {len(fail)}")
    print("\n마지막 거래일(=상폐 시점) 연도 분포:")
    print(yr.to_string())
    json.dump(dict(empty=empty, fail=fail),
              open(os.path.join(INTERIM, "delisted_full_fails.json"), "w"))

    # 상폐 직전 주가가 실제로 무너지는가 — 편향의 크기를 가늠한다
    rows = []
    for c, g in df.groupby("code"):
        if len(g) < 60:
            continue
        rows.append(dict(code=c, 마지막일=g["date"].iloc[-1].date(),
                         최근1년=g["close"].iloc[-1] / g["close"].iloc[-250] - 1
                         if len(g) >= 250 else np.nan))
    st = pd.DataFrame(rows).dropna()
    if len(st):
        print(f"\n상폐 직전 1년 수익률: 중앙 {st['최근1년'].median():+.1%}  "
              f"평균 {st['최근1년'].mean():+.1%}  "
              f"-50% 이하 {(st['최근1년'] <= -0.5).mean():.1%}")
        print("  이 값이 크게 음수라면, 이들을 뺀 채 돌린 기존 결과는 "
              "수익률이 부풀려져 있었다는 뜻이다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
