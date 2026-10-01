# -*- coding: utf-8 -*-
"""월말 패널 — 투자자의 네 가지 질문을 '그 달 말에 알 수 있던 정보'로만 계산.

  A 시장 관심   이 업종·종목에 돈이 몰리고 있나      (업종 모멘텀, 상대강도, 거래대금 추세)
  B 안정성      망하지 않을 회사인가                   (부채비율, 유동비율, 이자보상, 발생액, F-score)
  C 성장성      커지고 있나                            (매출·영업이익 증가, ROE 와 그 변화)
  D 저평가      그런데도 싸게 거래되나                 (E/P, B/P, S/P, EBIT/EV, CFO/P — 업종 내 순위 포함)

point-in-time 규칙
  · 재무: 분기 보고서는 법정기한이 지난 **다음 월말**부터 사용 (build_fundamentals.py 머리말).
  · 주가: 월말 종가(수정주가). 결과는 **익월** 수익률.
  · 시가총액 = 수정주가 × 수정기준 주식수.
      수정기준 주식수 = (NI/EPS 로 구한 그 당시 주식수) × C_true(보고서 분기말)
      C_true = 실제종가 / 수정종가 (fetch_actual_price.py). 없으면 EPS 소급 추정 C.
  · 거래대금도 같은 C 로 보정한다 — 일봉 거래량이 비수정이라 분할 전 구간의
    '수정종가×거래량' 은 실제 거래대금의 1/C 로 찍힌다(삼성전자 2018 이전은 1/50).

산출: data/interim/fund_panel.parquet
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import INTERIM, RAW_D

AVAIL_MONTH = {1: 5, 2: 8, 3: 11, 4: 4}    # 분기 → 사용 시작 월 (4Q 는 이듬해)


def load_daily():
    a = pd.read_parquet(os.path.join(RAW_D, "daily_long.parquet"))
    b = pd.read_parquet(os.path.join(RAW_D, "delisted_full.parquet"))
    b = b[~b["code"].isin(set(a["code"]))]
    d = pd.concat([a, b[a.columns]], ignore_index=True)
    halt = (d[["open", "high", "low"]] <= 0).any(axis=1) | (d["volume"] <= 0)
    d = d[~halt].sort_values(["code", "date"]).reset_index(drop=True)
    return d


def market_calendar(d):
    n = d.groupby("date").size()
    return n[n >= 300].index          # 대부분 종목이 거래한 날 = 시장 거래일


def shares_table():
    w = pd.read_parquet(os.path.join(INTERIM, "fund_q.parquet"))
    p = os.path.join(INTERIM, "actual_close_q.parquet")
    if os.path.exists(p):
        c = pd.read_parquet(p)
        qe = pd.to_datetime(c["qend"])
        c["t"] = qe.dt.year * 4 + qe.dt.quarter - 1
        w = w.merge(c[["code", "t", "C_true"]], on=["code", "t"], how="left")
        # 회사별로 C_true 를 앞뒤로 채운다(조회가 비는 분기는 이웃 분기와 같다 — 변화가
        # 있던 해는 4개 분기를 모두 조회했으므로)
        w["C_true"] = w.groupby("code")["C_true"].transform(lambda s: s.ffill().bfill())
        w["C_use"] = w["C_true"].fillna(w["C"])
        w["C_src"] = np.where(w["C_true"].notna(), "actual", "eps")
    else:
        print("  !! actual_close_q.parquet 없음 — EPS 기반 C 사용 (부정확)")
        w["C_use"], w["C_src"] = w["C"], "eps"
    w["shares_q"] = w["shares_raw"] * w["C_use"]
    # 단위 오기(디와이에이 2026 반기 순이익 18조) 같은 외톨이를 버린다:
    # 직전 3개 유효값의 중앙값에서 3배 넘게 벗어나면 결측 처리. 과거만 본다(룩어헤드 없음).
    w = w.sort_values(["code", "t"])
    med = w.groupby("code")["shares_q"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=2).median())
    out = (np.log(w["shares_q"] / med).abs() > np.log(3))
    w.loc[out, "shares_q"] = np.nan
    w["shares_q"] = w.groupby("code")["shares_q"].transform(
        lambda s: s.rolling(3, min_periods=1).median())
    # 적자·소액 EPS 분기는 주식수를 못 구한다 → 직전 값을 최대 12개 분기(3년) 이어 쓴다.
    # (전에는 4개 분기라, 그보다 길게 비면 시가총액이 없어져 유니버스에서 빠졌다)
    w["shares_q"] = w.groupby("code")["shares_q"].ffill(limit=12)
    # 외국기업(코드 9xxxxx)은 USD·CNY 등으로 보고한다 → 제외
    w = w[~w["code"].str.startswith("9")]
    return w


def fundamentals_metrics(w):
    """보고서 단위 지표. 1년 전 같은 분기 값은 t-4."""
    w = w.sort_values(["code", "t"]).copy()
    g = w.groupby("code", sort=False)

    def ly(c):
        k = w[["code", "t", c]].copy()
        k["t"] = k["t"] + 4
        return w[["code", "t"]].merge(k, on=["code", "t"], how="left")[c].values

    w["debt"] = w[["st_debt", "lt_debt", "bonds"]].fillna(0).sum(axis=1)
    w["debt_ratio"] = w["liab"] / w["equity"]
    w["cur_ratio"] = w["cur_assets"] / w["cur_liab"]
    w["int_cov"] = w["op_ttm"] / w["fin_cost_ttm"].where(w["fin_cost_ttm"] > 0)
    w["accrual"] = (w["ni_ttm"] - w["cfo_ttm"]) / w["assets"]
    w["roa"] = w["ni_ttm"] / w["assets"]
    w["roe"] = w["ni_own_ttm"] / w["equity_own"].where(w["equity_own"] > 0)
    w["gpm"] = (w["gross_ttm"] if "gross_ttm" in w else np.nan) / w["revenue_ttm"]
    w["opm"] = w["op_ttm"] / w["revenue_ttm"]
    w["turn_a"] = w["revenue_ttm"] / w["assets"]
    w["lev"] = w["liab"] / w["assets"]

    for c in ("revenue_ttm", "op_ttm", "roe", "roa", "cur_ratio", "lev", "gpm",
              "turn_a", "shares_q", "assets", "ni_own_ttm"):
        w[c + "_ly"] = ly(c)
    w["rev_g"] = w["revenue_ttm"] / w["revenue_ttm_ly"] - 1
    w.loc[w["revenue_ttm_ly"] <= 0, "rev_g"] = np.nan
    w["op_g"] = (w["op_ttm"] - w["op_ttm_ly"]) / w["assets_ly"]     # 자산 대비 증분(적자 전환에도 정의됨)
    w["ni_g"] = (w["ni_own_ttm"] - w["ni_own_ttm_ly"]) / w["assets_ly"]
    w["d_roe"] = w["roe"] - w["roe_ly"]

    # Piotroski F-score (Piotroski 2000) — 9개 이진 신호
    f = pd.DataFrame(index=w.index)
    f["f1"] = w["roa"] > 0
    f["f2"] = w["cfo_ttm"] > 0
    f["f3"] = w["roa"] > w["roa_ly"]
    f["f4"] = w["cfo_ttm"] > w["ni_ttm"]
    f["f5"] = w["lev"] < w["lev_ly"]
    f["f6"] = w["cur_ratio"] > w["cur_ratio_ly"]
    f["f7"] = w["shares_q"] <= w["shares_q_ly"] * 1.02
    f["f8"] = w["gpm"] > w["gpm_ly"]
    f["f9"] = w["turn_a"] > w["turn_a_ly"]
    w["fscore"] = f.sum(axis=1).astype(float)
    w.loc[w["roa_ly"].isna(), "fscore"] = np.nan

    # 사용 가능 월
    y = w["year"] + (w["qn"] == 4).astype(int)
    m = w["qn"].map(AVAIL_MONTH)
    w["avail_ym"] = pd.PeriodIndex.from_fields(year=y, month=m, freq="M")
    return w


def monthly_prices(d, cal):
    d = d.copy()
    d["ym"] = d["date"].dt.to_period("M")
    g = d.groupby("code", sort=False)
    d["ret1"] = g["close"].pct_change()
    d["val"] = d["close"] * d["volume"]                      # C 보정 전 (수정가 × 비수정 거래량)
    d["val20"] = g["val"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    d["val120"] = g["val"].transform(lambda s: s.rolling(120, min_periods=80).mean())
    d["vol60"] = g["ret1"].transform(lambda s: s.rolling(60, min_periods=40).std())
    d["hi252"] = g["close"].transform(lambda s: s.rolling(252, min_periods=120).max())

    last = d.groupby(["code", "ym"]).tail(1).copy()
    mlast = pd.Series(cal).groupby(pd.Series(cal).dt.to_period("M")).max()
    last["mkt_last"] = last["ym"].map(mlast)
    last["traded_last"] = last["date"] == last["mkt_last"]
    last = last.sort_values(["code", "ym"])
    gl = last.groupby("code", sort=False)
    last["px"] = last["close"].astype(float)
    # 익월 수익률: 다음 달 스냅샷이 바로 다음 달이면 그 종가, 아니면(상폐 등) 마지막 종가
    nxt_px = gl["px"].shift(-1)
    nxt_ym = gl["ym"].shift(-1)
    consec = nxt_ym == (last["ym"] + 1)
    last["fwd"] = np.where(consec, nxt_px / last["px"] - 1, np.nan)
    # 데이터가 끝난 종목(상폐): 다음 스냅샷이 없으면 그 달의 마지막 종가로 청산
    ended = nxt_ym.isna() & (last["ym"] < last["ym"].max())
    last["ended"] = ended
    last.loc[ended, "fwd"] = 0.0     # 마지막 월말 이후 거래가 없다 → 그 가격으로 청산(보수 가정은 study 에서)
    # 다음 달에 상장폐지로 사라지는 종목 표시 — study 에서 '정리매매 손실' 가정을 얹는다
    last_ym = gl["ym"].transform("max")
    gone = last_ym < last["ym"].max() - 1
    last["delist_next"] = consec & (nxt_ym == last_ym) & gone
    for k in (1, 6, 12):
        last[f"px_l{k}"] = gl["px"].shift(k).where(gl["ym"].shift(k) == last["ym"] - k)
    last["mom6_1"] = last["px_l1"] / last["px_l6"] - 1
    last["mom12_1"] = last["px_l1"] / last["px_l12"] - 1
    last["ret6"] = last["px"] / last["px_l6"] - 1
    last["near52"] = last["px"] / last["hi252"]
    last["val_trend"] = np.log(last["val20"] / last["val120"])
    return last.drop(columns=["open", "high", "low", "volume", "frgn", "val", "ret1"],
                     errors="ignore")


def value_ratios(p):
    """밸류 지표 (시가총액이 바뀌면 다시 부른다 — trade.py 가 네이버 실제 시총으로 덮어쓸 때)."""
    p["ep"] = p["ni_own_ttm"] / p["mcap"]
    p["bp"] = p["equity_own"] / p["mcap"]
    p["sp"] = p["revenue_ttm"] / p["mcap"]
    p["cfp"] = p["cfo_ttm"] / p["mcap"]
    ev = p["mcap"] + p["debt"] - p["cash"].fillna(0)
    p["ebit_ev"] = p["op_ttm"] / ev.where(ev > 0)
    return p


def build():
    print("일봉 로드")
    d = load_daily()
    cal = market_calendar(d)
    print(f"  {len(d):,}행 / {d['code'].nunique()}종목 / 거래일 {len(cal)}")
    m = monthly_prices(d, cal)
    print(f"  월말 스냅샷 {len(m):,}행")

    w = fundamentals_metrics(shares_table())
    keep = ["code", "t", "year", "qn", "avail_ym", "name", "market", "ind", "ind_name",
            "C_use", "C_src", "shares_q", "assets", "liab", "equity", "equity_own", "cash", "debt",
            "revenue_ttm", "op_ttm", "ni_ttm", "ni_own_ttm", "cfo_ttm", "capex_ttm",
            "div_paid_ttm", "debt_ratio", "cur_ratio", "int_cov", "accrual", "roa", "roe",
            "opm", "rev_g", "op_g", "ni_g", "d_roe", "fscore"]
    w = w[[c for c in keep if c in w]]
    # 같은 사용월에 보고서가 둘이면(지각 제출 등) 최신 분기
    w = w.sort_values(["code", "avail_ym", "t"]).drop_duplicates(["code", "avail_ym"], keep="last")
    # 전년 동기 비교가 안 되는 분기(2016 분기 — 2015 는 연간만 있다)는 직전 보고서의
    # 성장 지표를 최대 3개 분기까지 이어 쓴다. 그 시점에 알던 최신 정보라 룩어헤드가 아니다.
    # 이걸 안 하면 2017-05 ~ 2018-03 이 통째로 빈다(성장 결측 → 유니버스 0).
    grow = ["rev_g", "op_g", "ni_g", "d_roe", "fscore"]
    w[grow] = w.groupby("code")[grow].ffill(limit=3)

    # 월말 ym 에 사용 가능한 최신 보고서 붙이기 (merge_asof)
    m = m.sort_values("ym")
    m["ym_i"] = m["ym"].astype("int64")
    w["ym_i"] = w["avail_ym"].astype("int64")
    w = w.sort_values("ym_i")
    p = pd.merge_asof(m, w.drop(columns=["avail_ym"]), on="ym_i", by="code", direction="backward")
    p["age_q"] = (p["ym"].dt.year * 4 + (p["ym"].dt.month - 1) // 3) - p["t"]
    p = p[p["t"].notna() & (p["age_q"] <= 3)]          # 보고서가 9개월 넘게 끊긴 회사는 제외

    # 시가총액·실제 거래대금
    p["mcap"] = p["px"] * p["shares_q"]
    # 거래대금 보정: 월말이 속한 분기의 C 가 필요하지만 여기선 보고서 분기 C 로 근사.
    #   그 사이 분할이 있으면 몇 달 동안 1/k 로 낮게 잡힌다 → 유동성 필터가 약간 보수적.
    p["val20_k"] = p["val20"] * p["C_use"].fillna(1)
    p["val120_k"] = p["val120"] * p["C_use"].fillna(1)
    p["px_actual"] = p["px"] * p["C_use"].fillna(1)

    value_ratios(p)
    p["sector"] = p["ind"].astype(str).str[:2]
    p = p.drop(columns=["ym_i"])
    p.to_parquet(os.path.join(INTERIM, "fund_panel.parquet"), index=False)
    print(f"fund_panel {len(p):,}행 / {p['code'].nunique()}사 / {p['ym'].min()}~{p['ym'].max()}")
    print(p[["mcap", "ep", "bp", "rev_g", "op_g", "roe", "fscore", "mom6_1"]].describe().T.round(3))
    return p


if __name__ == "__main__":
    build()
