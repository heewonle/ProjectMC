# -*- coding: utf-8 -*-
"""실측 마찰 모델로 핵심 기법 재계산.

기존: 모든 매매에 편도 0.10% 일괄 적용.
수정: 체결 방식에 따라 마찰을 다르게 매긴다.

  · 동시호가 체결(시가·종가 단일가) → 스프레드 0. 전원 같은 가격에 체결된다.
        대신 상한가 마감 종목은 **매수 자체가 불가**하므로 거래에서 제외한다.
  · 장중 시장가 체결(돌파·ORB 등) → 호가 스프레드를 크로스한다.
        실측 1틱 중앙값 = 주가의 0.125%. 0.5틱(패시브 혼합) ~ 2틱(급등주 추격) 범위로 검정.

시장충격은 10만원 주문 기준 거래대금의 0.001% 수준이라 무시한다(frictions.py A2).
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import INTERIM, RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
from frictions import tick_size, limit_up, limit_down

START, END = "2024-01-02", "2026-09-21"


def prep(universe="RVOL급증", topn=20):
    c = pd.read_parquet(os.path.join(INTERIM, "candidates.parquet"))
    rc = {"RVOL급증": "rank_rvol", "거래대금상위": "rank_val"}[universe]
    c = c[(c[rc] <= topn) & c["date"].between(START, END)].copy()
    c["rk"] = c[rc]
    c["mkt"] = np.where(c["market"] == "KOSDAQ", "KOSDAQ", "KOSPI")
    # 호가단위 (진입가 기준)
    t_close = np.zeros(len(c)); t_open = np.zeros(len(c))
    lu = np.zeros(len(c), dtype=bool); ld = np.zeros(len(c), dtype=bool)
    for m in ("KOSPI", "KOSDAQ"):
        s = (c["mkt"] == m).values
        if not s.any():
            continue
        t_close[s] = tick_size(c.loc[s, "close"].values, c.loc[s, "date"].values, m)
        t_open[s] = tick_size(c.loc[s, "open"].values, c.loc[s, "date"].values, m)
        lu[s] = limit_up(c.loc[s, "p_close"].values, c.loc[s, "close"].values,
                         c.loc[s, "date"].values, m)
        ld[s] = limit_down(c.loc[s, "p_close"].values, c.loc[s, "open"].values,
                           c.loc[s, "date"].values, m)
    c["tick_close_pct"] = t_close / c["close"]
    c["tick_open_pct"] = t_open / c["open"]
    c["limit_up_close"] = lu
    c["limit_down_open"] = ld
    c["tax"] = c["date"].dt.year.map(TAX).fillna(0.0018)
    return c


def overnight(c, fillable=True, extra_slip=0.0):
    """종가베팅: D 종가 동시호가 매수 → D+1 시가 동시호가 매도.

    동시호가는 단일가매매라 스프레드가 없다. extra_slip은 잔여 마찰(호가 잔량 등)
    을 보수적으로 얹고 싶을 때만 쓴다.
    """
    x = c.copy()
    x["n_open"] = x["n_open"] if "n_open" in x else np.nan
    if fillable:
        x = x[~x["limit_up_close"]]                # 상한가 마감 → 매수 불가
    buy = x["close"] * (1 + extra_slip) * (1 + FEE_BUY)
    sell = x["n_open"] * (1 - extra_slip) * (1 - FEE_SELL - x["tax"])
    x = x.assign(net=sell / buy - 1, gross=x["n_open"] / x["close"] - 1)
    return x.dropna(subset=["net"])


def intraday_vb(c, k=0.5, ticks=1.0):
    """변동성 돌파: 장중 시장가 → 진입·청산 모두 스프레드를 크로스한다."""
    x = c[c["p_high"].notna()].copy()
    lv = x["open"] + k * (x["p_high"] - x["p_low"])
    filled = x["high"] >= lv
    x = x[filled].copy()
    lv = lv[filled]
    entry = np.maximum(lv, x["open"])
    slip_in = ticks * x["tick_open_pct"]      # 진입 시점 호가단위 근사
    slip_out = ticks * x["tick_close_pct"]
    buy = entry * (1 + slip_in) * (1 + FEE_BUY)
    sell = x["close"] * (1 - slip_out) * (1 - FEE_SELL - x["tax"])
    return x.assign(net=sell / buy - 1, gross=x["close"] / entry - 1)


def agg(x, topn=10, label=""):
    if len(x) == 0:
        return dict(구분=label, 체결=0)
    g = x.sort_values(["date", "rk"]).groupby("date").head(topn)
    d = g.groupby("date")["net"].mean()
    dg = g.groupby("date")["gross"].mean()
    return dict(구분=label, 체결=len(g), 매매일=len(d),
                비용前=dg.mean(), 비용後=d.mean(),
                t값=d.mean() / d.std() * np.sqrt(len(d)) if d.std() > 0 else np.nan,
                최종자산=round(100_000 * (1 + d).prod()))


def main(universe="RVOL급증"):
    c = prep(universe)
    # 익일 시가 부착
    d = pd.read_parquet(os.path.join(INTERIM, "daily_clean.parquet"))
    d = d.sort_values(["code", "date"])
    d["n_open"] = d.groupby("code")["open"].shift(-1)
    d["n_date"] = d.groupby("code")["date"].shift(-1)
    c = c.merge(d[["code", "date", "n_open", "n_date"]], on=["code", "date"], how="left")
    c = c[(c["n_date"] - c["date"]).dt.days <= 5]
    surge = c[c["p_ret"] >= 0.15]

    rows = []
    # ── 종가베팅 ──
    rows.append(agg(overnight(c, fillable=False, extra_slip=0.001),
                    label="종가베팅 [기존 가정: 편도 0.10% 일괄]"))
    rows.append(agg(overnight(c, fillable=False, extra_slip=0.0),
                    label="종가베팅 [동시호가=스프레드 0, 미체결 무시]"))
    rows.append(agg(overnight(c, fillable=True, extra_slip=0.0),
                    label="종가베팅 [스프레드 0 + 상한가 미체결 반영]"))
    rows.append(agg(overnight(c, fillable=True, extra_slip=0.0005),
                    label="종가베팅 [+ 잔여마찰 0.05% 보수적]"))
    rows.append(agg(overnight(surge, fillable=False, extra_slip=0.001),
                    label="급등주 종가베팅 [기존 가정]"))
    rows.append(agg(overnight(surge, fillable=True, extra_slip=0.0),
                    label="급등주 종가베팅 [실측 마찰]"))
    rows.append(agg(overnight(surge, fillable=True, extra_slip=0.0005),
                    label="급등주 종가베팅 [실측 + 잔여 0.05%]"))
    # ── 장중 돌파 (대조) ──
    for tk, lab in ((0.5, "0.5틱"), (1.0, "1틱 = 실측 중앙 0.125%"), (2.0, "2틱")):
        rows.append(agg(intraday_vb(c, ticks=tk), label=f"변동성돌파 K=0.5 [{lab}]"))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, f"frictions_{universe}.csv"),
              index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 240, "display.unicode.east_asian_width", True)
    print(f"\n■ 실측 마찰 모델 적용 — {universe} (2024.01~2026.09, 매일 상위10 동일비중)")
    print(df.to_string(index=False, float_format=lambda v: f"{v:+.5f}"))
    return df


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "RVOL급증")
