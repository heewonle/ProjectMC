# -*- coding: utf-8 -*-
"""기술적 지표·단기 이상현상 15종 — 한국 시장 (2015~2026).

ProjectUS(미국)에서 돌린 것과 **같은 15종을 같은 방식으로** 돌린다.
전부 신호일 종가 매수 -> 익일 종가 매도. 공매도 신호는 반대 방향.

대중 지표 8종
  I1 RSI(14) 과매도 <30 / <20 매수, 과매수 >70 공매도
  I2 이동평균 골든크로스 (9일이 20일을 상향 돌파)
  I3 볼린저 밴드 하단 이탈 / 하단 복귀 / 상단 돌파 공매도
  I4 거래량 3배 급증 + 양봉

학술 이상현상 7종
  A1 단기 반전 — 전일/5일 수익 하위·상위 10% (Jegadeesh 1990)
  A2 MAX 효과 — 최근 20일 최대 일간수익 상위 10% 공매도 (Bali 2011)
  A3 52주 신고가 근접 (George & Hwang 2004)
  A4 월말·월초 효과

한국이 미국과 다른 점 — 결과를 가르는 것은 대부분 여기다
  · **증권거래세**가 매도에 붙는다. 2015~18 0.30%, 2024 0.18%, 2025 0.15%,
    2026 0.20%. 미국은 SEC 수수료 0.00278% 뿐이다.
    왕복 비용이 한국 0.33% vs 미국 0.103% — 3.2배다.
  · **개인 공매도가 사실상 막혀 있다.** 대주 물량이 제한적이고, 2020-03~2021-05,
    2023-11~2024-03 전면 금지 기간이 있었다. 공매도 전략은 '참고'로만 읽어야 한다.
  · **가격제한폭 ±30%** 가 있어 극단 수익이 잘리고, 상한가 종목은 매수 체결이
    안 된다(§4.10). 여기서는 일봉 종가 매매라 동시호가 체결을 가정한다.

주의: 유동성 문턱은 **전일까지의** 20일 평균 거래대금으로만 건다.
당일 거래대금으로 거르면 그날 마감까지를 미리 아는 것이다(ProjectUS h5 함정).
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
from run_regime import load_clean, RVOL_WIN, MIN_PRICE, MIN_VALMA
from run_friday import tstat

SLIP = 0.0010              # 편도 — engine.SLIP 과 동일(한국 호가단위가 굵다)
SHORT_BAN = [("2020-03-16", "2021-05-02"), ("2023-11-06", "2024-03-31")]


def prep():
    d = load_clean()
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)

    d["p_close"] = g["close"].shift(1)
    d["ret"] = d["close"] / d["p_close"] - 1
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean().shift(1))

    ch = g["close"].diff()
    d["_u"] = ch.clip(lower=0)
    d["_d"] = (-ch).clip(lower=0)
    au = d.groupby("code")["_u"].transform(lambda s: s.rolling(14, min_periods=14).mean())
    ad = d.groupby("code")["_d"].transform(lambda s: s.rolling(14, min_periods=14).mean())
    d["rsi"] = 100 - 100 / (1 + au / ad.replace(0, np.nan))

    d["ma9"] = g["close"].transform(lambda s: s.rolling(9, min_periods=9).mean())
    d["ma20"] = g["close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    d["ma9_p"] = g["ma9"].shift(1)
    d["ma20_p"] = g["ma20"].shift(1)

    d["sd20"] = g["close"].transform(lambda s: s.rolling(20, min_periods=20).std())
    d["bb_low"] = d["ma20"] - 2 * d["sd20"]
    d["bb_up"] = d["ma20"] + 2 * d["sd20"]

    d["vol_ma20"] = g["volume"].transform(
        lambda s: s.rolling(20, min_periods=20).mean().shift(1))
    d["vspike"] = d["volume"] / d["vol_ma20"]

    d["max20"] = g["ret"].transform(lambda s: s.rolling(20, min_periods=20).max())
    d["hi252"] = g["close"].transform(lambda s: s.rolling(252, min_periods=200).max())
    d["near_hi"] = d["close"] / d["hi252"]
    d["ret5"] = g["close"].transform(lambda s: s / s.shift(5) - 1)
    d["n_close"] = g["close"].shift(-1)
    d["n_date"] = g["date"].shift(-1)

    # 기본 문턱 — 전부 전일까지의 정보
    ok = (d["p_close"] >= MIN_PRICE) & (d["val_ma"] >= MIN_VALMA) & \
         d["val_ma"].notna() & d["n_close"].notna() & \
         ((d["n_date"] - d["date"]).dt.days <= 5) & (d["ret"].abs() < 0.32)
    d = d[ok].copy()
    d["liq"] = d["val_ma"] >= d.groupby("date")["val_ma"].transform("median")
    d["year"] = d["date"].dt.year
    d["tax"] = d["year"].map(TAX).fillna(0.0020)
    banned = np.zeros(len(d), bool)
    for a, b in SHORT_BAN:
        banned |= d["date"].between(a, b).values
    d["short_ban"] = banned
    return d


def run(d, name, mask, short=False, slip=SLIP):
    g = d[mask & d["liq"]]
    if short:
        g = g[~g["short_ban"]]          # 공매도 금지 기간 제외
    if len(g) < 2000:
        return None
    r = g["n_close"] / g["close"] - 1
    if short:
        # 높은 데서 팔고 낮은 데서 산다. 세금은 매도(=진입)에 붙는다.
        gross = -r
        cost = 2 * slip + FEE_BUY + FEE_SELL + g["tax"]
    else:
        gross = r
        cost = 2 * slip + FEE_BUY + FEE_SELL + g["tax"]
    net = gross - cost
    s = net.groupby(g["date"]).mean()
    s0 = gross.groupby(g["date"]).mean()
    if len(s) < 100:
        return None
    yrs = (s.index.max() - s.index.min()).days / 365.25
    return dict(전략=name, 건수=len(g), 매매일=len(s), 일평균종목=len(g) / len(s),
                비용전=s0.mean(), 비용전t=tstat(s0),
                회당=s.mean(), t값=tstat(s), 승률=(s > 0).mean(),
                샤프=s.mean() / s.std() * np.sqrt(252) if s.std() else np.nan,
                연환산=(1 + s).prod() ** (1 / yrs) - 1)


def show(t):
    v = t.copy()
    v["일평균종목"] = t["일평균종목"].map(lambda x: f"{x:.0f}")
    for c in ("비용전", "회당"):
        v[c] = t[c].map(lambda x: f"{x*100:+.4f}%")
    for c in ("비용전t", "t값"):
        v[c] = t[c].map(lambda x: f"{x:+.2f}")
    v["승률"] = t["승률"].map(lambda x: f"{x*100:.1f}%")
    v["샤프"] = t["샤프"].map(lambda x: f"{x:.2f}")
    v["연환산"] = t["연환산"].map(lambda x: f"{x*100:+.1f}%")
    print(v.to_string(index=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 235, "display.unicode.east_asian_width", True)
    d = prep()
    avg_tax = d["tax"].mean()
    print(f"패널 {len(d):,}건 / {d['code'].nunique():,}종목 / "
          f"{d['date'].min().date()}~{d['date'].max().date()}")
    print(f"비용: 왕복 마찰 {2*SLIP*100:.2f}% + 수수료 {(FEE_BUY+FEE_SELL)*100:.3f}% "
          f"+ 증권거래세 평균 {avg_tax*100:.3f}%  =  {(2*SLIP+FEE_BUY+FEE_SELL+avg_tax)*100:.3f}%")
    print(f"  (미국 동일 검정의 왕복 비용은 0.103% — 한국이 "
          f"{(2*SLIP+FEE_BUY+FEE_SELL+avg_tax)/0.00103:.1f}배)")

    print()
    print("=" * 96)
    print("■ 1. 유튜브·블로그 기술적 지표 8종")
    print("=" * 96)
    rows = [
        run(d, "I1a RSI<30 과매도 매수", d["rsi"] < 30),
        run(d, "I1b RSI<20 극과매도 매수", d["rsi"] < 20),
        run(d, "I1c RSI>70 과매수 공매도", d["rsi"] > 70, short=True),
        run(d, "I2  골든크로스 (9일>20일 전환)",
            (d["ma9"] > d["ma20"]) & (d["ma9_p"] <= d["ma20_p"])),
        run(d, "I3a 볼린저 하단 이탈", d["close"] < d["bb_low"]),
        run(d, "I3b 볼린저 하단 복귀",
            (d["close"] > d["bb_low"]) & (d["low"] <= d["bb_low"])),
        run(d, "I3c 볼린저 상단 돌파 공매도", d["close"] > d["bb_up"], short=True),
        run(d, "I4  거래량 3배 + 양봉", (d["vspike"] >= 3) & (d["close"] > d["open"])),
    ]
    t1 = pd.DataFrame([r for r in rows if r])
    show(t1)

    print()
    print("=" * 96)
    print("■ 2. 학술 단기 이상현상 7종")
    print("=" * 96)
    d["ret_q"] = d.groupby("date")["ret"].transform(
        lambda s: pd.qcut(s, 10, labels=False, duplicates="drop"))
    d["max_q"] = d.groupby("date")["max20"].transform(
        lambda s: pd.qcut(s, 10, labels=False, duplicates="drop"))
    d["ret5_q"] = d.groupby("date")["ret5"].transform(
        lambda s: pd.qcut(s, 10, labels=False, duplicates="drop"))
    dom = d["date"].dt.day
    eom = d["date"].dt.days_in_month
    rows = [
        run(d, "A1a 단기반전 — 전일 최하위 10% 매수", d["ret_q"] == 0),
        run(d, "A1b 단기반전 — 전일 최상위 10% 공매도", d["ret_q"] == 9, short=True),
        run(d, "A1c 5일 수익 최하위 10% 매수", d["ret5_q"] == 0),
        run(d, "A2  MAX 효과 — 최근20일 최대수익 상위10% 공매도",
            d["max_q"] == 9, short=True),
        run(d, "A3  52주 신고가 98%↑ 매수", d["near_hi"] >= 0.98),
        run(d, "A4a 월말 (마지막 3일)", dom >= eom - 2),
        run(d, "A4b 월초 (1~3일)", dom <= 3),
    ]
    t2 = pd.DataFrame([r for r in rows if r])
    show(t2)

    # ── 비용 구조 분해 ───────────────────────────────────────────────
    print()
    print("=" * 96)
    print("■ 3. 한국이 불리한 이유 — 비용 전 최강 전략의 마찰 민감도")
    print("=" * 96)
    allt = pd.concat([t1, t2], ignore_index=True)
    best = allt.loc[allt["비용전t"].idxmax()]
    print(f"  대상: {best['전략']}  (비용 전 {best['비용전']*100:+.4f}%, t={best['비용전t']:+.2f})")
    mask_map = {
        "I1a RSI<30 과매도 매수": (d["rsi"] < 30, False),
        "I1b RSI<20 극과매도 매수": (d["rsi"] < 20, False),
        "I1c RSI>70 과매수 공매도": (d["rsi"] > 70, True),
        "I2  골든크로스 (9일>20일 전환)":
            ((d["ma9"] > d["ma20"]) & (d["ma9_p"] <= d["ma20_p"]), False),
        "I3a 볼린저 하단 이탈": (d["close"] < d["bb_low"], False),
        "I3b 볼린저 하단 복귀":
            ((d["close"] > d["bb_low"]) & (d["low"] <= d["bb_low"]), False),
        "I3c 볼린저 상단 돌파 공매도": (d["close"] > d["bb_up"], True),
        "I4  거래량 3배 + 양봉": ((d["vspike"] >= 3) & (d["close"] > d["open"]), False),
        "A1a 단기반전 — 전일 최하위 10% 매수": (d["ret_q"] == 0, False),
        "A1b 단기반전 — 전일 최상위 10% 공매도": (d["ret_q"] == 9, True),
        "A1c 5일 수익 최하위 10% 매수": (d["ret5_q"] == 0, False),
        "A2  MAX 효과 — 최근20일 최대수익 상위10% 공매도": (d["max_q"] == 9, True),
        "A3  52주 신고가 98%↑ 매수": (d["near_hi"] >= 0.98, False),
        "A4a 월말 (마지막 3일)": (dom >= eom - 2, False),
        "A4b 월초 (1~3일)": (dom <= 3, False),
    }
    mk, sh = mask_map[best["전략"]]
    g = d[mk & d["liq"]]
    if sh:
        g = g[~g["short_ban"]]
    r = g["n_close"] / g["close"] - 1
    gross = -r if sh else r
    rows = []
    for lab, cost in (("비용 없음", 0.0),
                      ("수수료만", FEE_BUY + FEE_SELL),
                      ("수수료+세금", FEE_BUY + FEE_SELL + g["tax"]),
                      ("+마찰 0.05% 편도", FEE_BUY + FEE_SELL + g["tax"] + 0.001),
                      ("+마찰 0.10% 편도", FEE_BUY + FEE_SELL + g["tax"] + 0.002)):
        s = (gross - cost).groupby(g["date"]).mean()
        yrs = (s.index.max() - s.index.min()).days / 365.25
        rows.append(dict(단계=lab, 회당=s.mean(), t값=tstat(s),
                         연환산=(1 + s).prod() ** (1 / yrs) - 1))
    t3 = pd.DataFrame(rows)
    v = t3.copy()
    v["회당"] = t3["회당"].map(lambda x: f"{x*100:+.4f}%")
    v["t값"] = t3["t값"].map(lambda x: f"{x:+.2f}")
    v["연환산"] = t3["연환산"].map(lambda x: f"{x*100:+.1f}%")
    print(v.to_string(index=False))
    print("  세금만으로 얼마가 사라지는지 보라. 미국에는 없는 항목이다.")

    for nm, t in (("kr_indicators", t1), ("kr_anomalies", t2), ("kr_cost_steps", t3)):
        t.to_csv(os.path.join(RESULTS, f"{nm}.csv"), index=False, encoding="utf-8-sig")
    print()
    print("  저장: results/kr_*.csv")


if __name__ == "__main__":
    main()
