# -*- coding: utf-8 -*-
"""월말 재조정 전 자료 갱신 — 일봉 → DART 최근 2년 → 실제종가(신규 종목) → 재무 패널.

스케줄러가 평일 20:30 에 부르지만 **다음 거래일이 그 달 마지막 거래일일 때만** 돈다
(나머지 날은 바로 끝난다). --now 를 주면 날짜와 상관없이 돈다.
20:30 인 이유: 네이버 일봉 종가는 2026-09-14 부터 넥스트레이드 애프터마켓(~20:00)
최종가다(projectmc-data-pitfalls #11). 그 전에 받으면 미완성 값이 들어간다.

    python src/fundamental/refresh.py [--now]
"""
import os, sys, subprocess, datetime as _dt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SRC, "live"))
import krx_calendar as cal          # noqa: E402

STEPS = [
    [os.path.join(SRC, "live", "refresh.py")],
    [os.path.join(HERE, "fetch_dart_bulk.py"), "--recent"],
    [os.path.join(HERE, "fetch_actual_price.py")],
    [os.path.join(HERE, "build_fundamentals.py"), "--reparse"],
    [os.path.join(HERE, "panel.py")],
]


def needed(today):
    nxt = cal.next_trading_day(today)
    return cal.next_trading_day(nxt).month != nxt.month


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    today = _dt.date.today()
    if "--now" not in sys.argv and not needed(today):
        print(f"{today}: 내일이 월말 거래일이 아니다 — 건너뜀")
        return 0
    steps = STEPS
    if "--skip-daily" in sys.argv:      # 일봉은 17:10 전진검증 refresh 가 이미 갱신했다(트랙 B 월말 스냅샷)
        steps = [s for s in STEPS if not s[0].endswith(os.path.join("live", "refresh.py"))]
    for st in steps:
        print(f"== {os.path.basename(st[0])} {' '.join(st[1:])}", flush=True)
        r = subprocess.run([sys.executable] + st, cwd=os.path.dirname(SRC))
        if r.returncode != 0:
            print(f"!! 실패: {st[0]} (코드 {r.returncode}) — 재조정은 stale-panel 로 멈춘다")
            return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
