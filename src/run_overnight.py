# -*- coding: utf-8 -*-
"""오버나이트 프리미엄 단독 연구 (2015~2026).

본 연구에서 유일하게 양(+)의 엣지가 확인된 지점이 '종가 매수 → 익일 시가 매도'다.
이것이 (1) 장기적으로 유지되는가 (2) 약세장에서도 유지되는가 (3) 비용 후에도 남는가
를 검정한다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW_D, RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
from frictions import limit_up
from run_friday_final import market_calendar
from run_regime import load_clean, RVOL_WIN, MIN_PRICE, MIN_VAL, MIN_VALMA
from benchmarks import index_series


def build(d, topn=20):
    _mkt = market_calendar(d)
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean().shift(1))
    d["rvol"] = d["val"] / d["val_ma"]
    d["days_span"] = g["date"].transform(lambda s: (s - s.shift(RVOL_WIN)).dt.days)
    d["ret"] = g["close"].pct_change()
    d["p_close"] = g["close"].shift(1)
    # 종가베팅: D일 종가 매수 → D+1 시가 매도  (선정은 D일 종가 시점 정보로 가능)
    d["n_open"] = g["open"].shift(-1)
    d["n_date"] = g["date"].shift(-1)
    ok = (d["close"] >= MIN_PRICE) & (d["val"] >= MIN_VAL) & (d["val_ma"] >= MIN_VALMA) & \
         d["rvol"].notna() & (d["days_span"] <= 34) & d["n_open"].notna() & \
         ((d["n_date"] - d["date"]).dt.days <= 5)
    c = d[ok].copy()
    c["rk"] = c.groupby("date")["rvol"].rank(ascending=False, method="first")
    c = c[c["rk"] <= topn].copy()
    c["gross"] = c["n_open"] / c["close"] - 1
    c = c[c["gross"].abs() < 0.35]
    # 상한가 마감 종목은 종가 동시호가에 매수 주문을 넣어도 체결되지 않는다
    # (장중에 이미 쌓인 매수 잔량 뒤에 서게 된다).
    c["limit_up_close"] = limit_up(c["p_close"].values, c["close"].values,
                                   c["date"].values, "KOSPI")
    # §3 함정 6 — 종목별 미거래일이 긴 휴장으로 둔갑하는 것을 차단
    c["hold_days"] = (c["n_date"] - c["date"]).dt.days
    c["mkt_days"] = c["date"].map(_mkt)
    return c[c["hold_days"] == c["mkt_days"]].copy()


def net(c, slip):
    tax = c["date"].dt.year.map(TAX).fillna(0.0020).values
    buy = c["close"].values * (1 + slip) * (1 + FEE_BUY)
    sell = c["n_open"].values * (1 - slip) * (1 - FEE_SELL - tax)
    return sell / buy - 1


def main():
    d = load_clean()
    c = build(d)
    ks = index_series("KOSPI", start="20141201")
    kyr = ks.groupby(ks.index.year).agg(["first", "last"])
    kyr["KOSPI"] = kyr["last"] / kyr["first"] - 1

    pd.set_option("display.width", 240, "display.unicode.east_asian_width", True)
    print(f"\n상한가 마감(종가 동시호가 매수 불가) 비중: {c['limit_up_close'].mean():.2%} "
          f"({c['limit_up_close'].sum():,}/{len(c):,})")
    print(f"  상한가 마감 종목의 익일 오버나이트: "
          f"{c.loc[c['limit_up_close'], 'gross'].mean():+.4%}")
    print(f"  나머지 종목:                        "
          f"{c.loc[~c['limit_up_close'], 'gross'].mean():+.4%}")

    SLIPS = (0.0, 0.0005, 0.001, 0.002)
    out = {}
    for fillable in (False, True):
        x = c[~c["limit_up_close"]].copy() if fillable else c.copy()
        for slip in SLIPS:
            x[f"net{slip}"] = net(x, slip)
        rows = []
        for y, g0 in x.groupby(x["date"].dt.year):
            g = g0.sort_values(["date", "rk"]).groupby("date").head(10)
            d0 = g.groupby("date")["gross"].mean()
            r = dict(연도=y, KOSPI=kyr["KOSPI"].get(y, np.nan), 매매일=len(d0),
                     일평균_비용前=d0.mean(),
                     t값=d0.mean() / d0.std() * np.sqrt(len(d0)))
            for slip in SLIPS:
                dd = g.groupby("date")[f"net{slip}"].mean()
                r[f"잔여{slip*100:.2f}%"] = (1 + dd).prod() - 1
            rows.append(r)
        out["체결가능만" if fillable else "미체결무시"] = pd.DataFrame(rows)

    for lab, df in out.items():
        print(f"\n■ 종가베팅 장기 검정 [{lab}] — RVOL급증 상위20, 매일 상위10 동일비중")
        print(df[["연도", "KOSPI", "매매일", "일평균_비용前", "t값",
                  "잔여0.00%", "잔여0.05%", "잔여0.10%", "잔여0.20%"]]
              .to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
        print(f"  비용前 일평균 양수: {(df['일평균_비용前']>0).sum()}/{len(df)}개년"
              f" | t>2인 해: {(df['t값']>2).sum()}개년")
        print("  연수익 양수: " + " | ".join(
            f"잔여{s_}% → {(df[f'잔여{s_}%']>0).sum()}/{len(df)}" for s_ in
            ("0.00", "0.05", "0.10", "0.20")))

    pd.concat([out["미체결무시"].assign(구분="미체결무시"),
               out["체결가능만"].assign(구분="체결가능만")]).to_csv(
        os.path.join(RESULTS, "overnight_longrun.csv"), index=False, encoding="utf-8-sig")
    return out


if __name__ == "__main__":
    main()
