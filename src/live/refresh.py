# -*- coding: utf-8 -*-
"""일봉 증분 갱신 — daily_long.parquet 를 최신 거래일까지 늘린다.

전체 재수집(2015~, 2,637종목)은 과하다. 최근 구간만 다시 받아 덮어쓴다.

수정주가 함정: 네이버는 수정주가를 준다. 액면분할·병합이 있으면 과거 가격이
통째로 바뀌므로 최근 구간만 이어붙이면 그 종목의 시계열이 어긋난다.
그래서 겹치는 날짜의 종가를 대조해 어긋난 종목은 전체를 다시 받는다.

  python src/live/refresh.py           # 최근 45일 갱신
  python src/live/refresh.py 90        # 최근 90일
"""
import os, sys, json, time, datetime as _dt
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW_D, INTERIM
from fetch_delisted import daily
import krx_calendar as cal
import krx_close

LONG = os.path.join(RAW_D, "daily_long.parquet")
FULL_START = "20150101"
WORKERS = 10
TOL = 0.002          # 겹침 구간 종가 허용 오차 (수정주가 변경 감지)


def expected_last(today, hour):
    """이 시점에 로컬 일봉의 최신 거래일이 얼마여야 하는가.

    거래일 당일 장 마감(15:30) 뒤라면 '오늘'이 최신이어야 한다. 그 전이거나
    휴장일이면 '직전 거래일'이다. 이 구분을 빼먹으면 장 마감 후 갱신이
    정상 성공해도 '최신 거래일이 어제여야 하는데 오늘이다'라는 허위 경고가 뜬다.
    """
    if cal.is_trading_day(today) and hour >= 16:
        return today
    x = today
    for _ in range(15):
        x -= _dt.timedelta(days=1)
        if cal.is_trading_day(x):
            return x
    raise RuntimeError("15일 내 거래일 없음 — 달력 확인 필요")


def _fetch_many(codes, start, end, label):
    out, fails, done = [], [], 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(daily, c, start, end): c for c in codes}
        for f in as_completed(futs):
            try:
                d = f.result()
                out.append(d) if d is not None and len(d) else fails.append(futs[f])
            except Exception:
                fails.append(futs[f])
            done += 1
            if done % 400 == 0:
                print(f"    {label} {done}/{len(codes)}", flush=True)
    return out, fails


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    back = int(sys.argv[1]) if len(sys.argv) > 1 else 45
    old = pd.read_parquet(LONG)
    # 2026-09-14 이후 종가는 KRX 종가로 보정돼 있다(krx_close.py). 새로 받는 네이버 값(NXT 최종가)과
    # 그대로 비교하면 0.6% 차이 때문에 2천여 종목이 '수정주가 변경'으로 오인돼 매번 전체 재수집이 돈다.
    # 비교·병합은 원래 네이버 값끼리 하고, 저장 뒤에 다시 보정한다.
    if os.path.exists(krx_close.AUDIT):
        a = pd.read_parquet(krx_close.AUDIT, columns=["code", "date", "naver_close"])
        old = old.merge(a, on=["code", "date"], how="left")
        old["close"] = old["naver_close"].fillna(old["close"]).astype(old["close"].dtype)
        old = old.drop(columns="naver_close")
    old_max = old["date"].max()
    print(f"기존 daily_long: {len(old):,}행 / {old['code'].nunique()}종목 / ~{old_max.date()}")

    today = _dt.date.today()
    start = (old_max - pd.Timedelta(days=back)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")
    codes = sorted(old["code"].unique().tolist())
    print(f"증분 수집: {len(codes)}종목 × {start}~{end}", flush=True)

    t0 = time.time()
    out, fails = _fetch_many(codes, start, end, "증분")
    if not out:
        print("수집 실패 — 네트워크/차단 확인 필요")
        return
    new = pd.concat(out, ignore_index=True)

    # 상장폐지 종목은 새 데이터가 없는 것이 **정상**이다. 그런데 매일
    # "실패 77종목"으로 찍히면 진짜 실패가 거기 숨는다 — 늘 뜨는 경고는
    # 곧 안 보이는 경고가 된다. 그래서 둘을 갈라서 센다.
    dl = set()
    dp = os.path.join(RAW_D, "delisted_full.parquet")
    if os.path.exists(dp):
        try:
            dl = set(pd.read_parquet(dp, columns=["code"])["code"].astype(str))
        except Exception:
            pass
    gone = [c for c in fails if str(c) in dl]
    real = [c for c in fails if str(c) not in dl]
    msg = f"  수집 {len(new):,}행 / {time.time()-t0:.0f}초"
    if gone:
        msg += f" / 상폐라 데이터 없음 {len(gone)}종목(정상)"
    if real:
        msg += f" / **실패 {len(real)}종목**"
    print(msg)
    if real:
        print(f"    실패 종목: {real[:10]}{' …' if len(real) > 10 else ''}")

    # ── 수정주가 변경 감지: 겹치는 날짜의 종가 대조 ──────────────────
    # 최근 2거래일의 불일치는 분할이 아니라 '미완성 봉'이다. 원본 수집이
    # 종가 동시호가(15:20~15:30) 전에 끝나면 그날 종가가 확정값이 아니다.
    # 실제로 2026-09-21 수집분이 15:24에 찍혀 1,940종목 종가가 어긋나 있었다.
    # 그걸 분할로 오인하면 매번 전체 재수집이 돈다.
    ov = old.merge(new[["code", "date", "close"]], on=["code", "date"],
                   how="inner", suffixes=("_o", "_n"))
    ov = ov[ov["close_o"] > 0]
    ov["gap"] = (ov["close_n"] / ov["close_o"] - 1).abs()
    stale_from = sorted(ov["date"].unique())[-2] if ov["date"].nunique() >= 2 else ov["date"].max()
    fresh = ov[ov["date"] < stale_from]
    stale = ov[(ov["date"] >= stale_from) & (ov["gap"] > TOL)]
    bad = sorted(fresh.loc[fresh["gap"] > TOL, "code"].unique().tolist())
    print(f"  겹침 대조 {len(ov):,}행")
    print(f"    최근 봉 보정: {len(stale):,}행 {stale['code'].nunique()}종목 "
          f"(미완성 봉이 확정값으로 교체됨)")
    print(f"    수정주가 변경 의심: {len(bad)}종목 (최근 2거래일 제외 구간)")
    if bad:
        print(f"    전체 재수집: {', '.join(bad[:8])}{' …' if len(bad) > 8 else ''}", flush=True)
        full, ffail = _fetch_many(bad, FULL_START, end, "전체")
        if full:
            fulld = pd.concat(full, ignore_index=True)
            old = old[~old["code"].isin(set(fulld["code"]))]
            new = new[~new["code"].isin(set(fulld["code"]))]
            new = pd.concat([new, fulld], ignore_index=True)
        if ffail:
            print(f"    재수집 실패 {len(ffail)}종목 — 기존 데이터 유지")

    # ── 병합: 새 데이터가 우선 ───────────────────────────────────────
    key = pd.MultiIndex.from_arrays([new["code"], new["date"]])
    oldk = pd.MultiIndex.from_arrays([old["code"], old["date"]])
    merged = pd.concat([old[~oldk.isin(key)], new], ignore_index=True)
    merged = merged.sort_values(["code", "date"]).reset_index(drop=True)

    exp = expected_last(today, _dt.datetime.now().hour)
    new_max = merged["date"].max().date()
    print(f"\n병합 후: {len(merged):,}행 / {merged['code'].nunique()}종목 / ~{new_max}")
    print(f"  추가된 거래일: {sorted(set(merged['date'][merged['date']>old_max].dt.date))}")

    merged.to_parquet(LONG, index=False)
    json.dump(dict(refreshed_at=_dt.datetime.now().isoformat(timespec="seconds"),
                   rows=len(merged), last_date=str(new_max), readjusted=bad,
                   stale_bars_fixed=int(len(stale)), fails=fails),
              open(os.path.join(INTERIM, "refresh_log.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"  저장: {LONG}")
    # NXT 오염 보정: 2026-09-14 이후 종가를 KRX 종가 단일가로 (실패해도 갱신 자체는 유지)
    try:
        krx_close.patch_long()
    except Exception as e:
        print(f"  !! KRX 종가 보정 실패 — 이 실행의 최근 종가는 NXT 최종가다: {e!r}")

    print()
    if cal.is_trading_day(today) and _dt.datetime.now().hour < 16:
        print(f"  !! 오늘({today})은 거래일이고 아직 16시 전이다. "
              f"장 마감 후 다시 돌려야 당일 봉이 완성된다.")
    elif str(new_max) != str(exp):
        print(f"  !! 최신 거래일이 {exp}여야 하는데 {new_max}다. 확인 필요.")
    else:
        print(f"  준비 완료 — 최신 거래일 {new_max} 까지 반영됨.")


if __name__ == "__main__":
    main()
