# -*- coding: utf-8 -*-
"""DART 재무정보 일괄다운로드 — **API 키 없이** 전 상장사 재무제표 2015~.

경로 (2026-10-01 실측)
  목록  POST https://opendart.fss.or.kr/disclosureinfo/fnltt/dwld/list.do
        → HTML 안의 download_ext002('2018','FQ','BS','2018_1Q_BS_....zip')
  파일  GET  https://opendart.fss.or.kr/cmm/downloadFnlttZip.do?fl_nm=<zip>
        **브라우저 UA + main.do 세션 쿠키가 있어야** zip 이 온다.
        curl 기본 UA 로 부르면 975바이트짜리 "잠시후에 다시" 오류 HTML 이 온다.

파일 구성
  {연도}_{1Q|2Q|3Q|4Q}_{BS|PL|CF|CE}_{생성시각}.zip
  zip 안에 별도(…_재무상태표_…txt)와 연결(…_연결_…txt) 두 개. cp949 탭 구분.
  CE(자본변동표)는 쓰지 않는다.

주의
  · 접수일자가 없다. 그래서 법정 제출기한 + 여유로 '알 수 있었던 날'을 정한다
    (build_fundamentals.py 참조).
  · 파일이 주기적으로 재생성된다(2025_1Q 가 2026-10-01 생성). 정정공시가
    반영된 값일 수 있어 아주 작은 사후정보가 섞인다 — 보고서에 적는다.
"""
import os, re, sys, time
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import DATA, UA

OUT = os.path.join(DATA, "raw", "dart_bulk")
BASE = "https://opendart.fss.or.kr"
MAIN = BASE + "/disclosureinfo/fnltt/dwld/main.do"
KINDS = ("BS", "PL", "CF")


def session():
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Language": "ko-KR,ko;q=0.9"})
    s.get(MAIN, timeout=30)
    return s


def listing(s):
    r = s.post(BASE + "/disclosureinfo/fnltt/dwld/list.do", timeout=30,
               headers={"Referer": MAIN, "X-Requested-With": "XMLHttpRequest"})
    r.raise_for_status()
    pat = re.compile(r"download_ext002\('(\d{4})',\s*'(\w+)',\s*'(\w+)',\s*'([^']+\.zip)'\)")
    return [dict(year=a, docu=b, kind=c, file=d) for a, b, c, d in pat.findall(r.text)]


def main():
    os.makedirs(OUT, exist_ok=True)
    s = session()
    files = [f for f in listing(s) if f["kind"] in KINDS]
    if "--recent" in sys.argv:
        # 정기 갱신: 최근 2개 사업연도만 (옛 파일도 재생성되지만 과거 결과를 바꾸지 않게 고정)
        import datetime as _dt
        y0 = _dt.date.today().year - 1
        files = [f for f in files if int(f["year"]) >= y0]
    print(f"목록 {len(files)}개 (BS/PL/CF)")
    have = set(os.listdir(OUT))
    for i, f in enumerate(files):
        name = f["file"]
        # 같은 분기·종류의 옛 생성본은 지운다(재생성되면 이름의 시각이 바뀐다)
        stem = "_".join(name.split("_")[:3]) + "_"
        old = [h for h in have if h.startswith(stem) and h != name]
        if name in have and os.path.getsize(os.path.join(OUT, name)) > 10_000:
            continue
        for a in range(4):
            r = s.get(BASE + "/cmm/downloadFnlttZip.do", params={"fl_nm": name},
                      headers={"Referer": MAIN}, timeout=120)
            if r.content[:2] == b"PK":
                with open(os.path.join(OUT, name), "wb") as fh:
                    fh.write(r.content)
                for o in old:
                    os.remove(os.path.join(OUT, o))
                print(f"  [{i+1}/{len(files)}] {name} {len(r.content)/1e6:.1f}MB")
                break
            time.sleep(3 * (a + 1))
            s = session()
        else:
            print(f"  !! 실패 {name}")
        time.sleep(0.5)


if __name__ == "__main__":
    main()
