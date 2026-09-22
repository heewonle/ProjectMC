# -*- coding: utf-8 -*-
"""상장폐지 종목 일봉 수집 (생존편향 보정용).

상폐 목록은 KIND에서 브라우저로 1회 수집 -> data/external/delisted_codes.csv
  * KIND는 JS 기반 anti-bot 때문에 requests로는 표 내용을 주지 않는다 (브라우저 필요).
  * KIND의 내부 companyId는 종목코드 앞 5자리와 같다 → +"0" 하면 6자리 종목코드.
  * 스팩 소멸합병/피흡수합병/완전자회사화/이전상장은 제외했다. 이들은 주가가
    붕괴해 사라진 것이 아니므로 생존편향의 원인이 아니다.

네이버 siseJson은 상폐 종목의 과거 일봉을 계속 제공한다 → 편향 보정이 가능하다.
"""
import os, sys, json, re
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get, INTERIM, RAW_D

EXT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "external")
ROW = re.compile(r'\["?(\d{8})"?,\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*(\d+),\s*([\d.\-]+)\]')


def daily(code, start="20230601", end="20260921"):
    r = get("https://api.finance.naver.com/siseJson.naver",
            params={"symbol": code, "requestType": 1, "startTime": start,
                    "endTime": end, "timeframe": "day"})
    rows = ROW.findall(r.text)
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume", "frgn"])
    for c in ("open", "high", "low", "close", "volume", "frgn"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["code"] = code
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df


def main():
    d = pd.read_csv(os.path.join(EXT, "delisted_codes.csv"), dtype={"code": str})
    print(f"부실 상장폐지 {len(d)}종목 일봉 수집 …")
    out, fail = [], []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(daily, c): c for c in d["code"]}
        for f in as_completed(futs):
            try:
                x = f.result()
                out.append(x) if x is not None and len(x) else fail.append(futs[f])
            except Exception:
                fail.append(futs[f])
    df = pd.concat(out, ignore_index=True).sort_values(["code", "date"])
    p = os.path.join(RAW_D, "delisted_daily.parquet")
    df.to_parquet(p, index=False)
    n_ok = df["code"].nunique()
    print(f"  확보 {n_ok}/{len(d)}종목, {len(df):,}행 (실패 {len(fail)})")
    print("saved", p)

    # 상폐 직전 주가 붕괴 정도 확인
    m = d.set_index("code")
    stat = []
    for c, g in df.groupby("code"):
        g = g[g["date"] >= "2024-01-01"]
        if len(g) < 20:
            continue
        stat.append(dict(code=c, name=m.loc[c, "name"],
                         시작가=g["close"].iloc[0], 마지막가=g["close"].iloc[-1],
                         수익률=g["close"].iloc[-1] / g["close"].iloc[0] - 1,
                         마지막일=g["date"].iloc[-1].date()))
    st = pd.DataFrame(stat).sort_values("수익률")
    pd.set_option("display.width", 200, "display.unicode.east_asian_width", True)
    print("\n상폐 종목 2024년 이후 주가 변화 (하위 10):")
    print(st.head(10).to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    print(f"\n  중앙 수익률 {st['수익률'].median():+.1%} | 평균 {st['수익률'].mean():+.1%}")
    json.dump(fail, open(os.path.join(INTERIM, "delisted_fails.json"), "w"))


if __name__ == "__main__":
    main()
