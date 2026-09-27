# -*- coding: utf-8 -*-
"""네이버 데이터랩 검색어트렌드 수집 — '지속적 관심' 가설 검정용.

왜 이걸 모으는가
  §4.5 에서 '새로움' 형태의 주목도(거래량 급증·신고가)는 전부 기각됐다.
  그런데 §6.2 의 인과 구조는 **이미 오르던 종목일수록 휴장 프리미엄이 크다**고
  말한다. 그렇다면 '지속적 관심'이 남아 있는 가설이다. 검색량이 그걸
  직접 재는 지표다.

플랫폼 — **NAVER API HUB(네이버 클라우드)이지 developers.naver.com 이 아니다**
  처음에 openapi.naver.com + X-Naver-Client-Id 로 붙였다가 401 을 받았다.
  API HUB 가 발급하는 키는 NCloud API Gateway 방식이다.
    호스트  https://naveropenapi.apigw.ntruss.com
    경로    /datalab/v1/search
    헤더    X-NCP-APIGW-API-KEY-ID / X-NCP-APIGW-API-KEY
  Client Secret 이 40자면 이쪽이다(developers 쪽은 10자 안팎).

키는 환경변수에서만 읽는다
    setx NAVER_CLIENT_ID "..."
    setx NAVER_CLIENT_SECRET "..."

**정규화가 이 데이터의 급소다.**
  API 는 절대 검색량이 아니라 **0~100 상대값**을 준다. 게다가 정규화 기준이
  쿼리마다 독립적이라, A 종목의 50 과 B 종목의 50 이 같은 검색량이 아니다.
  단면 비교가 핵심인 연구에서 이건 치명적이다.

  그래서 `probe` 로 **먼저 실측한다.** 같은 키워드를 다른 조합·다른 기간으로
  조회해 값이 어떻게 바뀌는지 본다. 구글 뉴스 시각이 가짜였던 것처럼,
  문서만 믿고 수집부터 하면 안 된다.

  한 쿼리에 키워드 그룹을 여러 개 넣으면 **그 안에서는 같은 기준**으로
  정규화된다(확인 필요). 그렇다면 공통 기준 종목을 끼워 체인으로 이으면
  종목 간 비교가 가능해진다 — `probe` 가 그 가정을 검정한다.

  python src/fetch_datalab.py probe     # 정규화 동작 실측 (먼저 할 것)
  python src/fetch_datalab.py fetch     # 수집 (probe 통과 후)
"""
import os, sys, json, time, datetime as _dt
import urllib.request, ssl
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA

OUT = os.path.join(DATA, "raw", "datalab")
URL = "https://naveropenapi.apigw.ntruss.com/datalab/v1/search"
PAUSE = 0.3
MAX_GROUPS = 5          # 한 쿼리당 키워드 그룹 상한
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE


def headers():
    cid = os.environ.get("NAVER_CLIENT_ID", "").strip()
    sec = os.environ.get("NAVER_CLIENT_SECRET", "").strip()
    if not cid or not sec:
        print("환경변수 NAVER_CLIENT_ID / NAVER_CLIENT_SECRET 가 없다.")
        print("  API HUB 에서 발급 후 setx 로 등록하고 새 터미널을 열 것.")
        sys.exit(2)
    return {"X-NCP-APIGW-API-KEY-ID": cid, "X-NCP-APIGW-API-KEY": sec,
            "Content-Type": "application/json"}


def query(groups, start, end, unit="date", retries=3):
    """groups = [(이름, [키워드...]), ...]  최대 5개."""
    body = json.dumps({
        "startDate": start, "endDate": end, "timeUnit": unit,
        "keywordGroups": [{"groupName": n, "keywords": k} for n, k in groups],
    }).encode()
    for a in range(retries):
        try:
            r = urllib.request.Request(URL, data=body, headers=headers())
            with urllib.request.urlopen(r, timeout=30, context=CTX) as f:
                return json.loads(f.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8")[:200]
            if e.code in (429, 500, 502, 503) and a < retries - 1:
                time.sleep(2 ** a)
                continue
            raise RuntimeError(f"HTTP {e.code} {msg}")
        except Exception:
            if a == retries - 1:
                raise
            time.sleep(2 ** a)


def to_frame(res):
    rows = []
    for g in res.get("results", []):
        for p in g.get("data", []):
            rows.append(dict(group=g["title"], date=p["period"], ratio=p["ratio"]))
    return pd.DataFrame(rows)


# ────────────────────────────────────────────────────────────────────────
# 정규화 실측 — 수집 전에 반드시 통과해야 한다
# ────────────────────────────────────────────────────────────────────────
def probe():
    sys.stdout.reconfigure(encoding="utf-8")
    A, B, C = "삼성전자", "SK하이닉스", "카카오"
    s, e = "2026-06-01", "2026-09-23"
    print("■ 정규화 동작 실측")
    print(f"  기간 {s} ~ {e} / 키워드 {A}, {B}, {C}")

    print("\n[1] 단독 조회 — 각자 최댓값이 100 이 되는가")
    solo = {}
    for k in (A, B, C):
        d = to_frame(query([(k, [k])], s, e))
        solo[k] = d.set_index("date")["ratio"]
        print(f"  {k:10s} n={len(d)}  min {d['ratio'].min():6.2f}  "
              f"max {d['ratio'].max():6.2f}")
    same = all(abs(v.max() - 100) < 1e-6 for v in solo.values())
    print(f"  -> 전부 최댓값 100: {same}  "
          f"{'(단독 조회는 서로 비교 불가)' if same else ''}")

    print("\n[2] 묶어서 조회 — 한 쿼리 안에서는 공통 기준인가")
    d = to_frame(query([(k, [k]) for k in (A, B, C)], s, e))
    piv = d.pivot(index="date", columns="group", values="ratio")
    mx = piv.max()
    print(piv.describe().loc[["min", "max", "mean"]].round(2).to_string())
    print(f"  각 그룹 최댓값: {dict(mx.round(2))}")
    one_is_100 = abs(mx.max() - 100) < 1e-6 and (mx < 100).sum() >= 1
    print(f"  -> **한 그룹만 100, 나머지는 그 이하: {one_is_100}**")
    print(f"     {'공통 기준이다 — 그룹 간 비교 가능' if one_is_100 else '공통 기준이 아니다 — 비교 불가'}")

    print("\n[3] 체인 가능성 — 같은 키워드가 다른 조합에서 같은 비율을 주는가")
    d2 = to_frame(query([(A, [A]), (B, [B])], s, e)).pivot(
        index="date", columns="group", values="ratio")
    r_3 = (piv[A] / piv[B]).replace([np.inf, -np.inf], np.nan).dropna()
    r_2 = (d2[A] / d2[B]).replace([np.inf, -np.inf], np.nan).dropna()
    j = pd.concat([r_3.rename("3개조합"), r_2.rename("2개조합")], axis=1).dropna()
    if len(j):
        err = (j["3개조합"] / j["2개조합"] - 1).abs()
        print(f"  A/B 비율을 3개조합과 2개조합에서 각각 계산")
        print(f"  상대오차: 중앙 {err.median()*100:.4f}%  최대 {err.max()*100:.4f}%")
        ok = err.max() < 0.02
        print(f"  -> **비율이 조합과 무관: {ok}**")
        print(f"     {'체인 연결 가능 — 기준 종목을 끼워 전 종목 비교 가능' if ok else '조합마다 비율이 달라짐 — 체인 불가'}")
    else:
        print("  겹치는 날짜 없음")

    print("\n[4] 기간 의존성 — 기간을 바꾸면 같은 날 값이 바뀌는가")
    d3 = to_frame(query([(A, [A])], "2026-08-01", "2026-09-23"))
    m = solo[A].reindex(d3["date"].values).dropna()
    cmp_ = pd.concat([m.rename("긴기간"),
                      d3.set_index("date")["ratio"].rename("짧은기간")],
                     axis=1).dropna()
    if len(cmp_):
        e2 = (cmp_["긴기간"] - cmp_["짧은기간"]).abs()
        print(f"  같은 날 값 차이: 중앙 {e2.median():.3f}  최대 {e2.max():.3f}")
        print(f"  -> 기간마다 재정규화: {e2.max() > 0.01}  "
              f"(**기간을 고정해야 시계열 비교가 된다**)")

    print("\n■ 판정")
    print("  [2] 와 [3] 이 모두 True 여야 종목 간 단면 비교가 가능하다.")
    print("  하나라도 False 면 이 데이터로는 §9-1 가설을 검정할 수 없다.")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if cmd == "probe":
        probe()
    else:
        print("아직 probe 만 구현돼 있다. 정규화 검증을 먼저 통과할 것.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
