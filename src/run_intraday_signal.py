# -*- coding: utf-8 -*-
"""장중 상승 신호로 당일 +3% — 복합 신호를 시간봉으로 정면 검정한다.

물음
  가격·거래량·(공시·뉴스)을 묶은 복합 신호로 "장중 상승세인 종목"을 골라
  당일 매수·매도로 회당 +3%를 낼 수 있는가.

**이 검정의 급소는 선별 룩어헤드다.** ProjectUS 에서 두 번 당했다.
  1차 — ORB 를 당일 전체 거래량으로 선별  -> 샤프 4.08 이 -2.99 로 뒤집힘
  2차 — 09:30~10:30 거래량으로 고르고 09:30 에 진입 -> +0.23% 가 -0.09% 로
        엣지의 95%가 '선별 구간 안'에 있었다.

그래서 여기서는 시간축을 물리적으로 자른다.
  관측창  09:00 ~ 10:00  (첫 시간봉 하나. 이 안의 정보만 신호로 쓴다)
  진입    10:00 봉 시가   (관측이 끝난 **다음** 가격)
  청산    당일 종가       (목표 도달 시 그 자리에서 익절)
관측창과 진입 사이에 겹침이 없다. 신호 계산에 쓰는 봉은 09시봉뿐이고
진입가는 10시봉 시가다.

데이터
  data/raw/hourly/hourly.parquet — 2023-09 ~ 2026-09, 2,145종목, 730거래일.
  하루 6봉(09~14시)이 1,455,012 종목일 중 99.996%. 첫봉 시가는 일봉 시가와
  91.6% 가 정확히 일치한다(스케일 동일). 어긋나는 8.4%는 제외한다.

  **마지막 봉은 종가가 아니다.** 14시봉은 15:00 까지만 담고 15:00~15:30
  (종가 동시호가 포함)이 없다. 그래서 청산가는 일봉 종가를 쓰고, 목표 도달
  판정만 봉 고가로 한다. 봉 고가가 일봉 고가에 못 미치는 경우가 6.5% 다.

  이 6.5%는 **전략에 유리한 쪽으로** 기운다. 15:00~15:30 에 목표를 넘긴
  종목은 도달로 안 잡혀 +3% 로 막히지 않고 종가 수익률을 그대로 받는다.
  즉 여기 실린 성과는 실제보다 약간 낙관적이다. 결론이 '안 된다'이므로
  이 편향은 결론을 흔들지 않는다 — 오히려 더 강하게 만든다.

순서 문제
  목표만 있고 손절이 없으면 순서 모호성이 사라진다. 고가가 목표에 닿았는지는
  봉으로 명확하고, 닿지 않았으면 종가 청산이다. 손절을 넣는 순간 '목표가
  먼저냐 손절이 먼저냐'를 일봉·시간봉으로는 못 가린다(§run_target3).
  그래서 기본 설계에 손절을 두지 않는다.

비용
  장중 시장가다. 동시호가(휴장 프리미엄 0.05%)보다 불리한 편도 0.10% 를 쓴다.
"""
import os, sys, math
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, RAW_H
from engine import TAX, FEE_BUY, FEE_SELL
from run_regime import load_clean, RVOL_WIN, MIN_PRICE, MIN_VALMA
from run_friday import tstat

SLIP = 0.0010          # 편도 — 장중 시장가
TARGET = 0.03          # 당일 목표 수익률
SCALE_TOL = 0.005      # 첫봉 시가 vs 일봉 시가 허용 오차
CACHE = os.path.join(RAW_H, "intraday_panel.parquet")


# ────────────────────────────────────────────────────────────────────────
# 패널
# ────────────────────────────────────────────────────────────────────────
def build(force=False):
    if os.path.exists(CACHE) and not force:
        return pd.read_parquet(CACHE)

    b = pd.read_parquet(os.path.join(RAW_H, "hourly.parquet"))
    b["dt"] = pd.to_datetime(b["dt"])
    b["date"] = b["dt"].dt.tz_localize(None).dt.normalize()
    b["h"] = b["dt"].dt.hour
    b = b[b["h"].between(9, 14)].sort_values(["code", "date", "dt"])

    nb = b.groupby(["code", "date"])["close"].transform("size")
    b = b[nb == 6]

    # 09시봉 — 관측창
    o = b[b["h"] == 9].groupby(["code", "date"], as_index=False).agg(
        o_open=("open", "first"), o_high=("high", "max"),
        o_low=("low", "min"), o_close=("close", "last"),
        o_vol=("volume", "sum"))

    # 10시봉 시가 — 진입가 / 10~14시봉 고가 — 목표 도달 판정
    e = b[b["h"] >= 10].groupby(["code", "date"], as_index=False).agg(
        e_open=("open", "first"), e_high=("high", "max"),
        e_low=("low", "min"), e_close=("close", "last"))

    x = o.merge(e, on=["code", "date"], how="inner")

    d = load_clean().sort_values(["code", "date"])
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean().shift(1))
    d["p_close"] = g["close"].shift(1)
    d["ret"] = d["close"] / d["p_close"] - 1
    d["pr_ret"] = g["ret"].shift(1)
    d["pr2_ret"] = g["ret"].shift(2)
    d["pr_rvol"] = g.apply(
        lambda t: (t["val"] / t["val"].rolling(RVOL_WIN, min_periods=RVOL_WIN)
                   .mean().shift(1)).shift(1), include_groups=False
    ).reset_index(level=0, drop=True)
    d["vol20"] = g["ret"].transform(
        lambda s: s.rolling(20, min_periods=20).std().shift(1))
    d["hi20"] = g["close"].transform(
        lambda s: s.rolling(20, min_periods=20).max().shift(1))
    d["ma20"] = g["close"].transform(
        lambda s: s.rolling(20, min_periods=20).mean().shift(1))

    keep = ["code", "date", "open", "high", "low", "close", "p_close", "val_ma",
            "pr_ret", "pr2_ret", "pr_rvol", "vol20", "hi20", "ma20"]
    x = x.merge(d[keep], on=["code", "date"], how="inner")

    # 스케일 검증 — 첫봉 시가가 일봉 시가와 같아야 같은 가격축이다
    x = x[(x["o_open"] / x["open"] - 1).abs() < SCALE_TOL]

    # 유동성 (휴장 프리미엄 연구와 동일 기준)
    x = x[(x["p_close"] >= MIN_PRICE) & (x["val_ma"] >= MIN_VALMA) &
          x["val_ma"].notna() & (x["e_open"] > 0) & (x["o_open"] > 0)]
    x = x[x["val_ma"] >= x.groupby("date")["val_ma"].transform("median")]

    # ── 09:00~10:00 안에서만 계산되는 신호 ──────────────────────────
    x["gap"] = x["o_open"] / x["p_close"] - 1
    x["h1"] = x["o_close"] / x["o_open"] - 1
    x["h1_tot"] = x["o_close"] / x["p_close"] - 1
    rng = (x["o_high"] - x["o_low"]).replace(0, np.nan)
    x["h1_rng"] = rng / x["o_open"]
    x["h1_pos"] = (x["o_close"] - x["o_low"]) / rng
    x["h1_val"] = x["o_close"] * x["o_vol"]
    x["h1_share"] = x["h1_val"] / x["val_ma"]          # 첫시간 거래대금 / 20일 일평균
    x = x.sort_values(["code", "date"])
    gg = x.groupby("code", sort=False)
    x["h1_rvol"] = x["h1_val"] / gg["h1_val"].transform(
        lambda s: s.rolling(20, min_periods=10).mean().shift(1))
    x["near20"] = x["o_close"] / x["hi20"] - 1
    x["ma_dev"] = x["o_close"] / x["ma20"] - 1

    # 시장 대비 (그날 전체 중앙값 차감) — 지수 베타를 신호에서 뺀다
    for c in ("h1", "h1_tot", "gap"):
        x[f"rel_{c}"] = x[c] - x.groupby("date")[c].transform("median")

    # ── 결과 ─────────────────────────────────────────────────────────
    x["fwd"] = x["close"] / x["e_open"] - 1               # 10:00 -> 종가
    x["up"] = x["e_high"] / x["e_open"] - 1               # 진입 후 최대 상승 (봉)
    x["dn"] = x["e_low"] / x["e_open"] - 1
    x["tax"] = x["date"].dt.year.map(TAX).fillna(0.0020)
    x = x[x["fwd"].abs() < 0.45].copy()

    x.to_parquet(CACHE, index=False)
    return x


SIGNALS = ["gap", "h1", "h1_tot", "h1_rng", "h1_pos", "h1_rvol", "h1_share",
           "rel_h1", "rel_h1_tot", "rel_gap", "near20", "ma_dev",
           "pr_ret", "pr2_ret", "pr_rvol", "vol20"]

LABEL = {
    "gap": "시가 갭", "h1": "첫시간 수익률", "h1_tot": "갭+첫시간",
    "h1_rng": "첫시간 변동폭", "h1_pos": "첫시간 종가위치",
    "h1_rvol": "첫시간 RVOL", "h1_share": "첫시간 거래대금/일평균",
    "rel_h1": "첫시간 초과(시장중앙 대비)", "rel_h1_tot": "갭+첫시간 초과",
    "rel_gap": "갭 초과", "near20": "20일고가 대비", "ma_dev": "20일선 이격",
    "pr_ret": "전일 수익률", "pr2_ret": "전전일 수익률",
    "pr_rvol": "전일 RVOL", "vol20": "20일 변동성",
}


def realized(x, target=TARGET):
    """목표 도달 시 익절, 아니면 종가 청산. 비용 차감 후."""
    hit = x["up"].values >= target
    r = np.where(hit, target, x["fwd"].values)
    cost = 2 * SLIP + FEE_BUY + FEE_SELL + x["tax"].values
    return pd.Series(r - cost, index=x.index), hit


def daily(net, dates):
    """**일별** 집계. 10만원 계좌는 하루 자본을 그날 후보에 나눠 넣는다.
    건별 평균은 '무한한 자본'을 가정하는 셈이다(§run_target3)."""
    return net.groupby(dates).mean()


def summ(s, label, extra=None):
    if s is None or len(s) < 40:
        return None
    yrs = (s.index.max() - s.index.min()).days / 365.25
    eq = (1 + s).cumprod()
    sd = s.std()
    out = dict(신호=label, 매매일=len(s), 회당=s.mean(), t값=tstat(s),
               승률=(s > 0).mean(),
               연환산=eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan,
               MDD=(eq / eq.cummax() - 1).min(),
               샤프=s.mean() / sd * np.sqrt(len(s) / yrs) if sd and yrs else np.nan)
    if extra:
        out.update(extra)
    return out


def show(t, pct=("회당",), pc1=("승률", "연환산", "MDD", "도달률")):
    v = t.copy()
    for c in pct:
        if c in v:
            v[c] = t[c].map(lambda z: f"{z*100:+.3f}%")
    for c in pc1:
        if c in v:
            v[c] = t[c].map(lambda z: f"{z*100:.1f}%")
    for c in ("t값", "샤프"):
        if c in v:
            v[c] = t[c].map(lambda z: f"{z:+.2f}")
    print(v.to_string(index=False))
