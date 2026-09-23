# -*- coding: utf-8 -*-
"""DART 공시 수집 — 장중 복합신호에 '공시' 축을 붙이기 위한 것.

키가 필요하다. 무료이고 즉시 발급된다.
  1. https://opendart.fss.or.kr  회원가입 -> 인증키 신청
  2. 발급된 키를 환경변수로 등록 (키를 코드나 대화에 붙여넣지 말 것)
       PowerShell:  setx DART_API_KEY "발급키"
     새 터미널을 열어야 적용된다.
  3. python src/fetch_dart.py

받는 것
  opendart list.json — 접수일자(rcept_dt) 기준 전체 공시 목록.
  일당 20,000회 호출 제한. 페이지당 100건, 하루 공시가 보통 500~2,000건이니
  거래일 1일당 5~20회. 3년(약 730거래일)이면 1만회 안쪽이라 하루에 끝난다.

**시각 문제를 반드시 보라.**
  list.json 의 rcept_dt 는 **날짜뿐이고 시각이 없다.** 장중 09:00~10:00 에
  공시가 났는지, 장 마감 후 16:00 에 났는지 구분이 안 된다. 그대로 쓰면
  '장 끝나고 난 공시'를 '10시에 알았다'고 치는 셈 — 룩어헤드다.

  해결: rcept_no 앞 8자리가 접수일자이고, 정확한 접수시각은 공시뷰어
  (dart.fss.or.kr/dsaf001/main.do?rcpNo=...) 에서만 나온다. 건별 조회가
  필요해 비싸다. 그래서 두 단계로 쓴다.
    (a) 1차 — 전일 장마감(15:30) 이후 ~ 당일 09:00 공시만 확실히 쓸 수 있는
        것으로 보고, **전일 접수분**을 당일 신호로 쓴다 (시각 불문 안전).
    (b) 2차 — 당일 접수분을 쓰려면 접수시각을 건별로 받아 10:00 이전만
        남긴다. 후보가 줄어든 뒤에 하면 호출량이 감당된다.
  (a)만으로도 '공시 다음날 장중 반응'이라는 가설은 검정된다.
"""
import os, sys, json, time, datetime as _dt
import urllib.request, urllib.parse, ssl
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA

OUT = os.path.join(DATA, "raw", "dart")
API = "https://opendart.fss.or.kr/api/list.json"
KEY_ENV = "DART_API_KEY"
PAUSE = 0.12
CTX = ssl.create_default_context()


def key():
    k = os.environ.get(KEY_ENV, "").strip()
    if not k:
        print(f"환경변수 {KEY_ENV} 가 없다. 파일 상단 주석의 발급 절차를 볼 것.")
        sys.exit(2)
    return k


def fetch_day(k, day, page=1, retries=4):
    q = urllib.parse.urlencode(dict(crtfc_key=k, bgn_de=day, end_de=day,
                                    page_no=page, page_count=100))
    for a in range(retries):
        try:
            with urllib.request.urlopen(f"{API}?{q}", timeout=30, context=CTX) as f:
                return json.loads(f.read().decode("utf-8"))
        except Exception as e:
            if a == retries - 1:
                return dict(status="ERR", message=f"{type(e).__name__} {e}")
            time.sleep(2 ** a)


def collect(days):
    k = key()
    os.makedirs(OUT, exist_ok=True)
    rows, fails = [], []
    for i, day in enumerate(days, 1):
        p, total = 1, None
        while True:
            r = fetch_day(k, day, p)
            st = r.get("status")
            if st == "013":            # 데이터 없음 (휴장일 등)
                break
            if st != "000":
                fails.append(dict(date=day, page=p, status=st,
                                  message=r.get("message")))
                break
            rows.extend(r.get("list", []))
            total = r.get("total_page", 1)
            if p >= total:
                break
            p += 1
            time.sleep(PAUSE)
        time.sleep(PAUSE)
        if i % 25 == 0 or i == len(days):
            print(f"  {i}/{len(days)}  {day}  누적 {len(rows):,}건  실패 {len(fails)}")
    if not rows:
        print("수집 0건. 키와 기간을 확인할 것.")
        if fails:
            print("  첫 실패:", fails[0])
        return None
    d = pd.DataFrame(rows)
    d["rcept_dt"] = pd.to_datetime(d["rcept_dt"], format="%Y%m%d")
    d = d.drop_duplicates(subset=["rcept_no"])
    pq = os.path.join(OUT, "disclosures.parquet")
    if os.path.exists(pq):
        old = pd.read_parquet(pq)
        d = pd.concat([old, d], ignore_index=True).drop_duplicates(subset=["rcept_no"])
    d.to_parquet(pq, index=False)
    json.dump(fails, open(os.path.join(OUT, "dart_fails.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n저장 {pq}  총 {len(d):,}건 / "
          f"{d['rcept_dt'].min().date()}~{d['rcept_dt'].max().date()} / "
          f"{d['stock_code'].replace('', pd.NA).nunique():,}종목")
    if fails:
        print(f"!! 실패 {len(fails)}건 — dart_fails.json 확인. "
              f"조용히 넘어가면 '공시 없음'으로 잘못 집계된다.")
    return d


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    lo = a[0] if a else "2023-09-01"
    hi = a[1] if len(a) > 1 else str(_dt.date.today())
    # 시간봉 패널의 거래일에만 맞춘다 (없는 날 호출은 낭비다)
    from run_regime import load_clean
    d = load_clean()
    days = d.loc[(d["date"] >= lo) & (d["date"] <= hi), "date"].drop_duplicates()
    days = sorted(days.dt.strftime("%Y%m%d"))
    print(f"■ DART 공시 수집  {lo} ~ {hi}  거래일 {len(days)}일")
    print(f"  예상 호출 {len(days)*8:,}~{len(days)*20:,}회 (일 한도 20,000)")
    collect(days)


if __name__ == "__main__":
    main()
