# -*- coding: utf-8 -*-
"""5분봉 전 종목 수집 (Yahoo, 최근 60일) — 사후선택 없는 5분봉 패널.

기존 bars_5m.parquet(fetch_multires.py)은 2026-06-26~09-21 동안 **한 번이라도 후보 상위에 든 723종목**만
받았다. 그런데 후보가 되는 이유가 '그날 크게 움직였기 때문'이라서, 그 풀에서 갭·돌파 전략을 돌리면
미래에 크게 움직일 종목을 미리 골라 둔 셈이 된다(사후선택). 이 파일은 전 종목을 받아 그 편향을 없앤다.
출력: data/raw/hourly/bars_5m_all.parquet
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import INTERIM, RAW_H
from fetch_multires import fetch, SUF


def main():
    u = pd.read_csv(os.path.join(INTERIM, "universe.csv"), dtype={"itemCode": str})
    codes = [(c, m) for c, m in zip(u["itemCode"], u["market"]) if m in SUF]
    out, fail, t0 = [], [], time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch, c, m, "5m"): c for c, m in codes}
        for f in as_completed(futs):
            try:
                d = f.result()
                (out.append(d) if d is not None else fail.append(futs[f]))
            except Exception:
                fail.append(futs[f])
    df = pd.concat(out, ignore_index=True)
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype("float32")
    df["volume"] = df["volume"].fillna(0).astype("int64")
    df.to_parquet(os.path.join(RAW_H, "bars_5m_all.parquet"), index=False)
    print(f"{df.code.nunique()}종목 {len(df):,}봉 {df.dt.min()}~{df.dt.max()}, 실패 {len(fail)}, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
