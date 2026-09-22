# -*- coding: utf-8 -*-
"""장기 일봉 수집 (2015~2026) — 레짐 의존성 검정용.

REPORT.md §6-5 한계("KOSPI 2,505→7,007 강세장 구간 특수성")를 직접 검정하기 위해
하락장 구간(2018, 2022)을 포함한 장기 데이터를 받는다.

주의: 상장폐지 보정은 2024~2026년분만 되어 있다. 2015~2023년 구간은
      생존편향이 더 크게 남으므로, 여기서 얻는 결론은 '구조의 부호'에 한정한다.
출력: data/raw/daily/daily_long.parquet
"""
import os, sys, json, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import INTERIM, RAW_D
from fetch_delisted import daily

START, END = "20150101", "20260921"
EXT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "external")


def main():
    u = pd.read_csv(os.path.join(INTERIM, "universe.csv"), dtype={"itemCode": str})
    codes = u["itemCode"].tolist()
    dlp = os.path.join(EXT, "delisted_codes.csv")
    if os.path.exists(dlp):
        codes += pd.read_csv(dlp, dtype={"code": str})["code"].tolist()
    codes = sorted(set(codes))
    print(f"{len(codes)}종목 × {START}~{END} 수집 시작", flush=True)

    out, fails, t0, done = [], [], time.time(), 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(daily, c, START, END): c for c in codes}
        for f in as_completed(futs):
            try:
                d = f.result()
                out.append(d) if d is not None and len(d) else fails.append(futs[f])
            except Exception:
                fails.append(futs[f])
            done += 1
            if done % 500 == 0:
                el = time.time() - t0
                print(f"  {done}/{len(codes)} ok={len(out)} fail={len(fails)} "
                      f"{el:.0f}s (eta {el/done*(len(codes)-done):.0f}s)", flush=True)
    df = pd.concat(out, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
    p = os.path.join(RAW_D, "daily_long.parquet")
    df.to_parquet(p, index=False)
    print("saved", p, df.shape, "종목:", df["code"].nunique(), "실패:", len(fails))
    print("기간:", df["date"].min().date(), "~", df["date"].max().date())
    json.dump(fails, open(os.path.join(INTERIM, "history_fails.json"), "w"))


if __name__ == "__main__":
    main()
