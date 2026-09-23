# -*- coding: utf-8 -*-
"""한국 특유 기법 — 외국인 수급 추종과 가격제한폭 활용.

지금까지 48종을 검정했지만 두 가지 차원을 전혀 건드리지 않았다.
둘 다 한국 시장에만 있거나, 한국에서 특히 강하게 믿어지는 것이다.

F. 외국인 수급 (일봉의 `frgn` = 외국인 소진율)
   "외국인이 사는 종목을 따라 사라" — 개인 사이에서 가장 널리 퍼진 규칙이고,
   외국인 투자자의 정보우위를 다룬 연구도 많다. 소진율의 **일별 변화**를
   순매수 방향의 대리변수로 쓴다.
     F1 전일 소진율 상승 상위 10% 매수
     F2 연속 상승일수 (3일·5일) 매수
     F3 소진율 하락 상위 10% 공매도 (참고 — 개인은 실행 불가)

L. 가격제한폭 (±30%, 2015-06-15 부터)
   미국에는 없는 제도다. 상한가에 갇힌 수요가 다음날로 이월된다는 믿음이 있다.
     L1 상한가 마감 다음날 (시가 매수 -> 종가 매도)
     L2 상한가 마감 다음날 (종가 매수 -> 익일 종가 매도)
     L3 상한가 근접(+25~30%) 마감 다음날
     L4 하한가 마감 다음날 반등

주의
  · 상한가 종목은 **당일 종가 매수가 불가능**하다(§4.10). 그래서 L1·L3 은
    '다음날' 진입만 본다. 다음날 시가도 갭으로 뛰면 불리하게 체결된다 —
    그건 실제 시가를 쓰므로 자동 반영된다.
  · `frgn` 은 소진율(외국인 한도 대비 사용률)이지 지분율이 아니다. 방향은
    같지만 크기는 종목마다 다르다. 그래서 **횡단면 분위**로만 쓴다.
  · 비용은 §4.5 와 동일 — 왕복 마찰 0.20% + 수수료 0.03% + 연도별 증권거래세.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
from run_regime import load_clean, RVOL_WIN, MIN_PRICE, MIN_VALMA
from run_friday import tstat
from frictions import limit_up, limit_down

SLIP = 0.0010


def prep():
    d = load_clean()
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)

    d["p_close"] = g["close"].shift(1)
    d["ret"] = d["close"] / d["p_close"] - 1
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean().shift(1))

    # 외국인 소진율 변화 — 0은 결측으로 본다(전체의 3~5%)
    d["frgn"] = d["frgn"].replace(0, np.nan)
    d["dfrgn"] = g["frgn"].diff()
    up = (d["dfrgn"] > 0).astype(float)
    d["up_streak"] = up.groupby(
        (up != up.groupby(d["code"]).shift()).cumsum()).cumsum() * up

    # 다음날 가격
    d["n_open"] = g["open"].shift(-1)
    d["n_close"] = g["close"].shift(-1)
    d["n2_close"] = g["close"].shift(-2)
    d["n_date"] = g["date"].shift(-1)

    lu = limit_up(d["p_close"].values, d["close"].values, d["date"].values, "KOSPI")
    ld = limit_down(d["p_close"].values, d["close"].values, d["date"].values, "KOSPI")
    d["limit_up"] = lu
    d["limit_down"] = ld

    ok = (d["p_close"] >= MIN_PRICE) & (d["val_ma"] >= MIN_VALMA) & \
         d["val_ma"].notna() & d["n_close"].notna() & \
         ((d["n_date"] - d["date"]).dt.days <= 5) & (d["ret"].abs() < 0.32)
    d = d[ok].copy()
    d["liq"] = d["val_ma"] >= d.groupby("date")["val_ma"].transform("median")
    d["tax"] = d["date"].dt.year.map(TAX).fillna(0.0020)
    return d


def run(d, name, mask, buy="n_open", sell="n_close", short=False, slip=SLIP):
    """신호일 다음날 buy 가격에 진입, sell 가격에 청산."""
    g = d[mask & d["liq"]].dropna(subset=[buy, sell])
    if len(g) < 1500:
        return None
    r = g[sell] / g[buy] - 1
    gross = -r if short else r
    cost = 2 * slip + FEE_BUY + FEE_SELL + g["tax"]
    s = (gross - cost).groupby(g["date"]).mean()
    s0 = gross.groupby(g["date"]).mean()
    if len(s) < 80:
        return None
    yrs = (s.index.max() - s.index.min()).days / 365.25
    return dict(전략=name, 건수=len(g), 매매일=len(s), 일평균종목=len(g) / len(s),
                비용전=s0.mean(), 비용전t=tstat(s0),
                회당=s.mean(), t값=tstat(s), 승률=(s > 0).mean(),
                연환산=(1 + s).prod() ** (1 / yrs) - 1)


def show(t):
    v = t.copy()
    v["일평균종목"] = t["일평균종목"].map(lambda x: f"{x:.0f}")
    for c in ("비용전", "회당"):
        v[c] = t[c].map(lambda x: f"{x*100:+.4f}%")
    for c in ("비용전t", "t값"):
        v[c] = t[c].map(lambda x: f"{x:+.2f}")
    v["승률"] = t["승률"].map(lambda x: f"{x*100:.1f}%")
    v["연환산"] = t["연환산"].map(lambda x: f"{x*100:+.1f}%")
    print(v.to_string(index=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 235, "display.unicode.east_asian_width", True)
    d = prep()
    print(f"패널 {len(d):,}건 / {d['code'].nunique():,}종목 / "
          f"{d['date'].min().date()}~{d['date'].max().date()}")
    print(f"  외국인 소진율 관측 {d['dfrgn'].notna().mean():.1%} / "
          f"상한가 {d['limit_up'].sum():,}건 / 하한가 {d['limit_down'].sum():,}건")

    # 소진율 변화가 정확히 0인 관측이 6.9% 있다(외국인 거래 없음). 동점이 몰려
    # qcut 이 깨지므로 제외하고 분위를 나눈다. 넣어두면 Q0/Q9 에 몰려
    # 롱숏 t 가 1.25 -> 3.38 로 부풀려진다.
    nz = d["dfrgn"].replace(0, np.nan)
    d["df_q"] = nz.groupby(d["date"]).transform(
        lambda s: pd.qcut(s, 10, labels=False, duplicates="drop"))

    print()
    print("=" * 96)
    print("■ 1. 외국인 수급 추종 — '외국인 따라 사라'")
    print("=" * 96)
    rows = [
        run(d, "F1a 소진율 상승 상위10% — 시가매수·종가매도", d["df_q"] == 9),
        run(d, "F1b 소진율 상승 상위10% — 종가매수·익일종가",
            d["df_q"] == 9, buy="n_close", sell="n2_close"),
        run(d, "F2a 소진율 3일 연속 상승", d["up_streak"] >= 3),
        run(d, "F2b 소진율 5일 연속 상승", d["up_streak"] >= 5),
        run(d, "F3  소진율 하락 상위10% 공매도 (참고)", d["df_q"] == 0, short=True),
    ]
    t1 = pd.DataFrame([r for r in rows if r])
    show(t1)
    print("  F3 은 개인 공매도가 막혀 있어 실행 불가 — 구조 확인용이다.")

    # ── 기저선 대비로 봐야 한다 ──────────────────────────────────────
    print()
    print("=" * 96)
    print("■ 1-2. 방향에 정보가 있는가 — 기저선과 분위 구조")
    print("=" * 96)
    x = d[d["liq"]].dropna(subset=["n_open", "n_close", "df_q"]).copy()
    x["df_q"] = x.groupby("date")["dfrgn"].transform(
        lambda s: pd.qcut(s, 10, labels=False, duplicates="drop"))
    x = x.dropna(subset=["df_q"])
    x["r_intra"] = x["n_close"] / x["n_open"] - 1
    base = x["r_intra"].mean()
    print(f"  기저선: 익일 시가->종가 전체 평균 {base*100:+.4f}% "
          f"(t={tstat(x.groupby('date')['r_intra'].mean()):+.2f})")
    print("  한국 주식은 장중에 내려가는 것이 기본값이다. 이걸 빼고 봐야 한다.")
    t1b = x.groupby("df_q").agg(건수=("r_intra", "size"),
                                익일장중=("r_intra", "mean")).reset_index()
    t1b["기저선대비"] = t1b["익일장중"] - base
    t1b = t1b.rename(columns={"df_q": "소진율변화_분위"})
    v = t1b.copy()
    for c in ("익일장중", "기저선대비"):
        v[c] = t1b[c].map(lambda z: f"{z*100:+.4f}%")
    print(v.to_string(index=False))
    ls = (x[x["df_q"] == 9].groupby("date")["r_intra"].mean()
          - x[x["df_q"] == 0].groupby("date")["r_intra"].mean())
    print(f"  롱숏 스프레드(상위10% - 하위10%): {ls.mean()*100:+.4f}%  t={tstat(ls):+.2f}")
    print("  분위가 U자면 '방향'이 아니라 '수급 강도'가 잡히는 것이다.")

    print()
    print("=" * 96)
    print("■ 2. 가격제한폭 활용 — 상한가·하한가 다음날")
    print("=" * 96)
    near_up = (d["ret"] >= 0.25) & (~d["limit_up"])
    rows = [
        run(d, "L1 상한가 마감 -> 익일 시가매수·종가매도", d["limit_up"]),
        run(d, "L2 상한가 마감 -> 익일 종가매수·다음날종가",
            d["limit_up"], buy="n_close", sell="n2_close"),
        run(d, "L3 상한가 근접(+25~30%) -> 익일 시가매수", near_up),
        run(d, "L4 하한가 마감 -> 익일 시가매수 (반등)", d["limit_down"]),
    ]
    t2 = pd.DataFrame([r for r in rows if r])
    show(t2)

    print()
    print("=" * 96)
    print("■ 3. 상한가 다음날 시가 갭 — 왜 지는가")
    print("=" * 96)
    lu = d[d["limit_up"] & d["liq"]].dropna(subset=["n_open", "n_close"])
    gap = lu["n_open"] / lu["close"] - 1
    intra = lu["n_close"] / lu["n_open"] - 1
    rows = [dict(구간="상한가 종가 -> 익일 시가(갭)", 평균=gap.mean(),
                 중앙=gap.median(), 양수비율=(gap > 0).mean()),
            dict(구간="익일 시가 -> 익일 종가(장중)", 평균=intra.mean(),
                 중앙=intra.median(), 양수비율=(intra > 0).mean())]
    t3 = pd.DataFrame(rows)
    v = t3.copy()
    for c in ("평균", "중앙"):
        v[c] = t3[c].map(lambda x: f"{x*100:+.3f}%")
    v["양수비율"] = t3["양수비율"].map(lambda x: f"{x*100:.1f}%")
    print(v.to_string(index=False))
    print(f"  상한가 {len(lu):,}건. 갭으로 뛴 뒤 장중에 되돌리면 따라잡기는 진다.")

    for nm, t in (("kr_flows", t1), ("kr_flow_deciles", t1b),
                  ("kr_limits", t2), ("kr_limitup_decomp", t3)):
        t.to_csv(os.path.join(RESULTS, f"{nm}.csv"), index=False, encoding="utf-8-sig")
    print()
    print("  저장: results/kr_flows.csv, kr_flow_deciles.csv, kr_limits.csv, kr_limitup_decomp.csv")


if __name__ == "__main__":
    main()
