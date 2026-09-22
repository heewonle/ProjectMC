# -*- coding: utf-8 -*-
"""KRX 휴장일 달력.

출처: 한국거래소 '증시일정 > 휴장일' (open.krx.co.kr), 2026-09-22 확인.
연도가 표에 없으면 조용히 추측하지 않고 예외를 낸다 — 휴장일수를 잘못 세면
전략의 발동일 자체가 틀어지고, 그건 §3 함정 6과 같은 종류의 오류다.
"""
import datetime as _dt

# KRX 공식 휴장일 (주말 제외). 연도를 추가할 때는 반드시 KRX 원문과 대조할 것.
HOLIDAYS = {
    2026: [
        "2026-01-01",  # 신정
        "2026-02-16", "2026-02-17", "2026-02-18",  # 설날
        "2026-03-02",  # 삼일절(대체휴일)
        "2026-05-01",  # 근로자의날
        "2026-05-05",  # 어린이날
        "2026-05-25",  # 석가탄신일(대체휴일)
        "2026-06-03",  # 임시공휴일
        "2026-07-17",  # 제헌절
        "2026-08-17",  # 광복절(대체휴일)
        "2026-09-24", "2026-09-25",  # 추석
        "2026-10-05",  # 개천절(대체휴일)
        "2026-10-09",  # 한글날
        "2026-12-25",  # 성탄절
        "2026-12-31",  # 연말휴장일
    ],
    2027: [
        "2027-01-01",  # 신정
        "2027-02-08", "2027-02-09",  # 설날(+대체휴일)
        "2027-03-01",  # 삼일절
        "2027-05-03",  # 노동절(대체휴일)
        "2027-05-05",  # 어린이날
        "2027-05-13",  # 석가탄신일
        "2027-07-19",  # 제헌절(대체휴일)
        "2027-08-16",  # 광복절(대체휴일)
        "2027-09-14", "2027-09-15", "2027-09-16",  # 추석
        "2027-10-04",  # 개천절(대체휴일)
        "2027-10-11",  # 한글날(대체휴일)
        "2027-12-27",  # 성탄절(대체휴일)
        "2027-12-31",  # 연말휴장일
    ],
}

COVERED = set(HOLIDAYS)
_HOL = {_dt.date.fromisoformat(s) for v in HOLIDAYS.values() for s in v}


def _check(d):
    if d.year not in COVERED:
        raise ValueError(
            f"{d.year}년 휴장일이 krx_calendar.HOLIDAYS에 없다. "
            f"open.krx.co.kr 증시일정>휴장일 에서 확인해 추가할 것.")


def is_trading_day(d):
    _check(d)
    return d.weekday() < 5 and d not in _HOL


def next_trading_day(d):
    n = d + _dt.timedelta(days=1)
    for _ in range(30):
        if is_trading_day(n):
            return n
        n += _dt.timedelta(days=1)
    raise RuntimeError("30일 내 거래일 없음 — 달력 확인 필요")


def closure_days(d):
    """d 종가 이후 다음 거래일 시가까지의 달력일수. 평일 정상이면 1."""
    return (next_trading_day(d) - d).days


def signal(d, min_days=2):
    """d가 매매일(휴장 min_days 이상 직전 거래일)인가."""
    if not is_trading_day(d):
        return False, 0, None
    n = next_trading_day(d)
    return (n - d).days >= min_days, (n - d).days, n


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    t = _dt.date.today()
    print(f"오늘 {t} ({'월화수목금토일'[t.weekday()]})  거래일={is_trading_day(t)}")
    d = t
    print("\n향후 매매일(휴장 2일 이상 직전 거래일):")
    for _ in range(120):
        if d.year not in COVERED:
            print(f"  (… {d.year}년 달력 미등록으로 중단)")
            break
        if is_trading_day(d):
            hit, n, nxt = signal(d)
            if hit:
                print(f"  {d} ({'월화수목금'[d.weekday()]})  휴장 {n}일  → 재개 {nxt}")
        d += _dt.timedelta(days=1)
