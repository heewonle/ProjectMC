# -*- coding: utf-8 -*-
"""KIND 공시 수집 — API 키 없이, 과거까지, **분 단위 접수시각**으로.

왜 DART 대신 KIND 인가
  DART OpenAPI 는 무료지만 키가 필요하고, 결정적으로 list.json 의 rcept_dt 가
  **날짜뿐이다.** 장중 09:00~10:00 에 난 공시인지 장 마감 후 16:00 에 난
  공시인지 구분이 안 된다. 그대로 쓰면 룩어헤드다.

  KIND(한국거래소 상장공시시스템)는 키가 없고, 과거 날짜가 열리고,
  **접수시각을 분 단위로 준다**(예 09:47). 이 연구에 필요한 것이 정확히 이것이다.

엔드포인트
  POST https://kind.krx.co.kr/disclosure/todaydisclosure.do
       method=searchTodayDisclosureSub, selDate=YYYY-MM-DD,
       currentPageSize=5000  -> 하루치를 **한 번에** 받는다 (페이지네이션 불필요)
  거래일 1일당 1요청. 3년이면 730요청. 공개 규제정보 시스템이므로
  예의상 요청 간격을 둔다(PAUSE).

종목코드 매핑
  KIND 행에는 회사명만 있고 종목코드가 없다. corpList.do 의 상장사 목록으로
  회사명 -> 종목코드를 붙인다. **상장폐지된 회사는 이 목록에 없다** —
  우리 패널 2,637종목 중 96.7%가 매핑되고 나머지는 상폐분이다.
  매핑 실패를 '공시 없음'으로 처리하면 생존편향이 생기므로, 실패 회사명을
  따로 남기고 분석에서 해당 종목일을 결측으로 뺀다.

시각의 의미
  접수시각이지 공표시각이 아니다. 둘 사이에 지연이 있을 수 있다. 그래서
  분석에서는 **10:00 이전 접수분만** 쓰되 여유를 두는 편이 안전하다.
"""
import os, sys, json, time, re, io
import urllib.request as ureq, urllib.parse as up, ssl
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA

OUT = os.path.join(DATA, "raw", "kind")
MAP = os.path.join(DATA, "external", "kind_corp_map.csv")
URL = "https://kind.krx.co.kr/disclosure/todaydisclosure.do"
CORP = "https://kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType=13"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124 Safari/537.36")
PAUSE = 0.8
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
TD = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
TAG = re.compile(r"<[^>]+>")
ACPT = re.compile(r"openDisclsViewer\('(\d+)'")
MKT = re.compile(r"alt='(코스피|코스닥|코넥스)'")


def corp_map(force=False):
    if os.path.exists(MAP) and not force:
        d = pd.read_csv(MAP, converters={"종목코드": str})
    else:
        r = ureq.Request(CORP, headers={"User-Agent": UA,
                                        "Referer": "https://kind.krx.co.kr/"})
        with ureq.urlopen(r, timeout=60, context=CTX) as f:
            t = f.read().decode("euc-kr")
        d = pd.read_html(io.StringIO(t), converters={"종목코드": str})[0]
        d = d[["회사명", "종목코드", "시장구분"]]
        os.makedirs(os.path.dirname(MAP), exist_ok=True)
        d.to_csv(MAP, index=False, encoding="utf-8-sig")
    d["종목코드"] = d["종목코드"].astype(str).str.strip().str.zfill(6)
    d["회사명"] = d["회사명"].astype(str).str.strip()
    # 동일 회사명 중복은 매핑에서 제외한다 (잘못 붙이느니 결측이 낫다)
    dup = d["회사명"].duplicated(keep=False)
    return dict(zip(d.loc[~dup, "회사명"], d.loc[~dup, "종목코드"])), int(dup.sum())


def fetch(day, retries=4):
    d = up.urlencode({
        "method": "searchTodayDisclosureSub", "currentPageSize": "5000",
        "pageIndex": "1", "orderMode": "0", "orderStat": "D",
        "forward": "todaydisclosure_sub", "chose": "S", "todayFlag": "N",
        "selDate": day, "marketType": ""}).encode()
    for a in range(retries):
        try:
            r = ureq.Request(URL, data=d, headers={
                "User-Agent": UA, "Referer": URL,
                "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
                "X-Requested-With": "XMLHttpRequest"})
            with ureq.urlopen(r, timeout=40, context=CTX) as f:
                return f.read().decode("utf-8", "replace")
        except Exception as e:
            if a == retries - 1:
                raise
            time.sleep(2 ** a)


def parse(html, day):
    out = []
    for r in ROW.findall(html):
        cells = [TAG.sub("", c).replace("&nbsp;", " ").strip() for c in TD.findall(r)]
        if len(cells) < 4:
            continue
        hm = cells[0]
        if not re.fullmatch(r"\d{2}:\d{2}", hm):
            continue
        a = ACPT.search(r)
        m = MKT.search(r)
        out.append(dict(date=day, time=hm, name=cells[1], title=cells[2],
                        filer=cells[3], acptno=a.group(1) if a else None,
                        market=m.group(1) if m else None))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    lo = a[0] if a else "2023-09-01"
    hi = a[1] if len(a) > 1 else "2026-09-23"
    os.makedirs(OUT, exist_ok=True)

    cmap, ndup = corp_map("--remap" in sys.argv)
    print(f"■ KIND 공시 수집  {lo} ~ {hi}")
    print(f"  회사명->종목코드 매핑 {len(cmap):,}개 (동명 중복 {ndup}개는 제외)")

    from run_regime import load_clean
    d = load_clean()
    days = d.loc[(d["date"] >= lo) & (d["date"] <= hi), "date"].drop_duplicates()
    days = sorted(days.dt.strftime("%Y-%m-%d"))

    pq = os.path.join(OUT, "disclosures.parquet")
    have = set()
    if os.path.exists(pq):
        old = pd.read_parquet(pq)
        have = set(old["date"].astype(str).unique())
        print(f"  기존 {len(old):,}건 / {len(have)}일 — 없는 날만 받는다")
    todo = [x for x in days if x not in have]
    print(f"  거래일 {len(days)}일 중 {len(todo)}일 수집 "
          f"(예상 {len(todo)*PAUSE/60:.0f}분)")

    rows, fails = [], []
    for i, day in enumerate(todo, 1):
        try:
            h = fetch(day)
            r = parse(h, day)
            if not r:
                fails.append(dict(date=day, reason="0건 파싱", length=len(h)))
            rows.extend(r)
        except Exception as e:
            fails.append(dict(date=day, reason=f"{type(e).__name__}: {e}"))
        if i % 50 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}  {day}  누적 {len(rows):,}건  실패 {len(fails)}")
        time.sleep(PAUSE)

    if not rows:
        print("수집 0건.")
        return
    n = pd.DataFrame(rows)
    n["code"] = n["name"].map(cmap)
    if os.path.exists(pq):
        n = pd.concat([pd.read_parquet(pq), n], ignore_index=True)
    n = n.drop_duplicates(subset=["acptno"]).sort_values(["date", "time"])
    n.to_parquet(pq, index=False)

    unmapped = n[n["code"].isna()]["name"].value_counts()
    json.dump(dict(fails=fails, unmapped=unmapped.head(200).to_dict()),
              open(os.path.join(OUT, "kind_fails.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print(f"\n저장 {pq}")
    print(f"  총 {len(n):,}건 / {n['date'].nunique()}일 / "
          f"종목코드 매핑 {n['code'].notna().mean():.1%} "
          f"({n['code'].nunique():,}종목)")
    hh = n["time"].str[:2].astype(int)
    print(f"  접수시각: 09시 이전 {(hh<9).mean():.1%} / "
          f"09~10시 {((hh>=9)&(hh<10)).mean():.1%} / "
          f"장중 10~15시 {((hh>=10)&(hh<15)).mean():.1%} / "
          f"15시 이후 {(hh>=15).mean():.1%}")
    if fails:
        print(f"!! 실패 {len(fails)}일 — kind_fails.json 확인. "
              f"조용히 넘기면 '공시 없음'으로 잘못 집계된다.")
    if len(unmapped):
        print(f"   미매핑 회사 {len(unmapped):,}개 (대부분 상장폐지). "
              f"분석에서 결측 처리할 것.")


if __name__ == "__main__":
    main()
