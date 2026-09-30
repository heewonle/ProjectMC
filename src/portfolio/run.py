# -*- coding: utf-8 -*-
"""포트폴리오 구성·리스크 관리로 'H1(미국 -2% 급락 다음날 ETF 시가→종가)'이 나아지는가

배경 (SCALPING_ARENA2.md)
  H1: 미국 S&P500 ≤ -2%인 다음 한국 거래일, KOSPI200 ETF 시가 단일가 매수 → 종가 단일가 매도.
      30년 291회, 회당 +0.186%, 연 약 10회 → 자금의 약 96%가 놀고 있다.
  휴장 프리미엄(REPORT §5): 휴장 2일 이상인 날 RVOL 상위 N종목 종가 단일가 매수 → 재개일 시가 단일가 매도. 연 약 55회.
  두 전략은 **보유 시간이 겹치지 않는다**(H1은 09:00~15:30 장중, 휴장 프리미엄은 15:30~다음 개장 오버나이트).
  → 같은 자금을 번갈아 쓸 수 있다. 포트폴리오로 얻을 수 있는 것은 '엣지 추가'가 아니라 '놀던 자금 활용'과 '위험 조절'이다.

사전 고정 (2026-09-30, 결과를 보기 전)
  기간: 2015-01 ~ 2026-09 (휴장 프리미엄 패널이 있는 구간). H1 단독은 1997~2026도 함께 낸다.
  구성 요소
    E  = H1 (KOSPI200 ETF: 2017-11-21 이후 278530, 이전 069500)
    E2 = H1을 KOSPI200 ETF 50% + 코스닥150 ETF(229200) 50%로 나눔 (229200 상장 2015-10 이후, 그 전은 E와 같음)
    H  = 휴장 프리미엄, 비율 기반 N종목 동일가중 (N = 3 / 5 / 10), 잔여마찰 편도 0.05% + 수수료 + 거래세(연도별)
    C  = 놀던 자금 이자(CMA 가정): 0% 기본, 민감도 연 2.5% (H 보유 중인 밤에는 이자 없음)
  포트폴리오
    P1 E 단독 / P2 H 단독(N=5) / P3 E + H(N=5) 같은 자금 번갈아 / P4 P3 + 이자 2.5%
    P5 P3에서 E → E2 / P6 P3에서 H의 N = 3·10
  리스크 관리 덧씌우기 (P3 기준)
    R1 변동성 목표: H 비중 = min(1, 과거 σ 중앙값 / 최근 26회 σ). 과거 정보만 사용(확장 창)
    R2 낙폭 제동: 자본이 고점 대비 -15% 이하이면 두 전략 비중 50%, 새 고점 회복 시 100%
    R3 H1 반켈리: E 비중 = clip(0.5 × 과거 평균/과거 분산, 0, 1), 과거 E 거래 20회 미만이면 0.5
    R4 R1 + R2
  같은 날 겹침: E가 있는 날이 휴장 전날이면 E를 15:19 연속매매로 반 틱(0.01%) 더 내고 팔아 그 돈으로 H를 산다.
  지표: 연 수익(CAGR), 연 변동성, 샤프(무위험 0), 최대 낙폭, 칼마, 최악 1회, 전반(2015-2020)·후반(2021-2026) CAGR,
        2025-03 이후 제외(네이버 종가가 NXT 가격이라 H 수익이 오염됐을 수 있는 구간) CAGR.
  10만원 정수 주 시뮬: 최종 설계 하나만(H는 3종목, E는 278530 정수 주).
출력: results/portfolio/*.csv
"""
import os, sys, time, importlib.util
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
OUT = os.path.join(ROOT, "results", "portfolio")
os.makedirs(OUT, exist_ok=True)

START, END = pd.Timestamp("2015-01-01"), pd.Timestamp("2026-09-30")
NXT_CUT = pd.Timestamp("2025-03-01")
HALF_TICK_EXIT = 0.0001
CASH_RATE = 0.025
DD_BRAKE, DD_W = -0.15, 0.5
SIGMA_WIN = 26

spec = importlib.util.spec_from_file_location("c4", os.path.join(SRC, "arena2", "cand_4", "run.py"))
c4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c4)
C4DATA = os.path.join(ROOT, "results", "arena2", "cand_4", "data")


# ── 구성 요소 ─────────────────────────────────────────────────────────

def h1_series():
    """E: KOSPI200 ETF H1 거래(날짜 → 순수익), E2용 코스닥150 H1 거래."""
    usc = c4.us_close_series(pd.read_parquet(os.path.join(C4DATA, "IDX_GSPC_1d.parquet")))
    k069 = c4.kr_daily(pd.read_parquet(os.path.join(C4DATA, "069500_KS_1d.parquet")))
    k278 = c4.kr_daily(pd.read_parquet(os.path.join(C4DATA, "278530_KS_1d.parquet")))
    k229 = c4.kr_daily(pd.read_parquet(os.path.join(C4DATA, "229200_KS_1d.parquet")))
    cut = pd.Timestamp("2017-11-21")
    k200 = pd.concat([k069[k069.index < cut], k278[k278.index >= cut]])
    e = c4.add_net(c4.select(c4.day_frame(k200, usc), "us_le", -0.02))["net"]
    q = c4.add_net(c4.select(c4.day_frame(k229, usc), "us_le", -0.02))["net"]
    ent = c4.add_net(c4.select(c4.day_frame(k278, usc), "us_le", -0.02))[["ent", "ext"]]
    return e, q, ent


def closure_series(topn):
    from run_regime import load_clean
    from run_friday_final import panel
    from run_closure import strat
    c = panel(load_clean())
    return strat(c, 2, topn=topn), c


# ── 포트폴리오 엔진 ────────────────────────────────────────────────────

def combine(cal, E, H, wE=None, wH=None, cash=0.0, dd_brake=False, pre_hol=None):
    """cal: 거래일 달력. E·H: 날짜 → 순수익. wE/wH: 날짜 → 비중(없으면 1).
    하루 순서: (장중) E → (종가 이후) H. 이자: H를 들고 있지 않은 밤마다 cash/365 × 달력일수."""
    eq, peak, rows = 1.0, 1.0, []
    dates = list(cal)
    for i, d in enumerate(dates):
        brake = DD_W if (dd_brake and eq / peak - 1 <= DD_BRAKE) else 1.0
        rE = rH = 0.0
        if d in E.index:
            w = (wE.get(d, 1.0) if wE is not None else 1.0) * brake
            r = E[d] - (HALF_TICK_EXIT if (pre_hol is not None and d in H.index) else 0.0)
            rE = w * r
            eq *= 1 + rE
        held = False
        if d in H.index:
            w = (wH.get(d, 1.0) if wH is not None else 1.0) * brake
            rH = w * H[d]
            eq *= 1 + rH
            held = w > 0
        if cash and i + 1 < len(dates):
            nights = (dates[i + 1] - d).days
            if not held:
                eq *= 1 + cash / 365 * nights
        peak = max(peak, eq)
        rows.append((d, eq, rE, rH))
    return pd.DataFrame(rows, columns=["date", "eq", "rE", "rH"]).set_index("date")


def metrics(name, df):
    eq = df["eq"]
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    d = eq.pct_change().fillna(eq.iloc[0] - 1)
    vol = d.std() * np.sqrt(252)
    mdd = (eq / eq.cummax() - 1).min()

    def seg(a, b):
        x = eq[(eq.index >= a) & (eq.index <= b)]
        if len(x) < 20:
            return np.nan
        base = eq[eq.index < a].iloc[-1] if (eq.index < a).any() else 1.0
        y = (x.index[-1] - (x.index[0] if base == 1.0 else eq[eq.index < a].index[-1])).days / 365.25
        return (x.iloc[-1] / base) ** (1 / y) - 1
    worst = min(df["rE"].min(), df["rH"].min())
    active = ((df["rE"] != 0) | (df["rH"] != 0)).mean()
    by_year = eq.groupby(eq.index.year).last() / eq.groupby(eq.index.year).last().shift(1).fillna(1.0) - 1
    return {"portfolio": name, "CAGR_%": cagr * 100, "vol_%": vol * 100, "sharpe": (d.mean() * 252) / vol if vol else np.nan,
            "MDD_%": mdd * 100, "calmar": cagr / -mdd if mdd < 0 else np.nan, "worst_trade_%": worst * 100,
            "active_days_%": active * 100, "CAGR_2015_20_%": seg(pd.Timestamp("2015-01-01"), pd.Timestamp("2020-12-31")) * 100,
            "CAGR_2021_26_%": seg(pd.Timestamp("2021-01-01"), END) * 100,
            "CAGR_pre_NXT_%": seg(pd.Timestamp("2015-01-01"), NXT_CUT - pd.Timedelta(days=1)) * 100,
            "neg_years": int((by_year < 0).sum()), "years": len(by_year)}, by_year


def vol_target_weights(H):
    s = H.rolling(SIGMA_WIN, min_periods=SIGMA_WIN).std().shift(1)          # 직전까지의 σ
    ref = s.expanding(min_periods=1).median()
    w = (ref / s).clip(upper=1.0).fillna(1.0)
    return w.to_dict()


def half_kelly_weights(E):
    m = E.expanding().mean().shift(1)
    v = E.expanding().var().shift(1)
    n = E.expanding().count().shift(1).fillna(0)
    w = (0.5 * m / v).clip(0, 1)
    w[n < 20] = 0.5
    return w.fillna(0.5).to_dict()


def selftest():
    cal = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    E = pd.Series([0.01], index=[cal[0]])
    H = pd.Series([0.02], index=[cal[1]])
    df = combine(cal, E, H)
    assert abs(df["eq"].iloc[-1] - 1.01 * 1.02) < 1e-12
    df2 = combine(cal, E, H, cash=0.0365)                               # 1/2→1/3 1밤 이자, 1/3→1/6 H 보유라 없음
    assert abs(df2["eq"].iloc[-1] - 1.01 * 1.0001 * 1.02) < 1e-12, df2
    Hs = pd.Series(np.r_[np.full(30, 0.01), np.full(30, 0.05)] * np.tile([1, -1], 30),
                   index=pd.bdate_range("2020-01-01", periods=60))
    w = vol_target_weights(Hs)
    assert w[Hs.index[10]] == 1.0 and w[Hs.index[-1]] < 1.0              # 변동성이 커지면 비중 축소, 과거만 사용
    Hs2 = Hs.copy(); Hs2.iloc[-1] = 9.9
    assert vol_target_weights(Hs2)[Hs.index[-1]] == w[Hs.index[-1]]      # 룩어헤드 교란
    print("selftest OK (5 checks)")


def main():
    t0 = time.time()
    selftest()
    E, Q, ent278 = h1_series()
    H5, c = closure_series(5)
    H3, _ = closure_series(3)
    H10, _ = closure_series(10)
    cal = pd.Index(sorted(c["date"].unique()))
    cal = cal[(cal >= START) & (cal <= END)]
    E_ = E[(E.index >= START) & (E.index <= END)]
    Q_ = Q.reindex(E_.index)
    E2 = (0.5 * E_ + 0.5 * Q_).fillna(E_)
    Hs = {n: h[(h.index >= START) & (h.index <= END)] for n, h in ((3, H3), (5, H5), (10, H10))}
    print(f"E {len(E_)}회, H5 {len(Hs[5])}회, 달력 {len(cal)}일 ({time.time()-t0:.0f}s)")

    # 두 전략의 상관(같은 주 기준) — 분산 효과의 크기
    wk = pd.DataFrame({"E": E_.groupby(E_.index.to_period("W")).sum(),
                       "H": Hs[5].groupby(Hs[5].index.to_period("W")).sum()}).dropna()
    corr = {"weeks_both": len(wk), "corr_E_H_same_week": wk.corr().iloc[0, 1] if len(wk) > 3 else np.nan}

    Z = pd.Series(dtype=float)
    ports = {
        "P1 E 단독": combine(cal, E_, Z),
        "P2 H 단독 (N=5)": combine(cal, Z, Hs[5]),
        "P3 E + H(N=5) 같은 자금": combine(cal, E_, Hs[5], pre_hol=True),
        "P4 P3 + 놀던 자금 이자 2.5%": combine(cal, E_, Hs[5], cash=CASH_RATE, pre_hol=True),
        "P5 P3, E를 KOSPI200·코스닥150 반반": combine(cal, E2, Hs[5], pre_hol=True),
        "P6a P3, H N=3": combine(cal, E_, Hs[3], pre_hol=True),
        "P6b P3, H N=10": combine(cal, E_, Hs[10], pre_hol=True),
        "R1 P3 + H 변동성 목표": combine(cal, E_, Hs[5], wH=vol_target_weights(Hs[5]), pre_hol=True),
        "R2 P3 + 낙폭 제동(-15%)": combine(cal, E_, Hs[5], dd_brake=True, pre_hol=True),
        "R3 P3 + E 반켈리": combine(cal, E_, Hs[5], wE=half_kelly_weights(E), pre_hol=True),
        "R4 P3 + R1 + R2": combine(cal, E_, Hs[5], wH=vol_target_weights(Hs[5]), dd_brake=True, pre_hol=True),
    }
    rows, years = [], {}
    for nm, df in ports.items():
        m, by = metrics(nm, df)
        rows.append(m)
        years[nm] = by
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "portfolios.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(years).to_csv(os.path.join(OUT, "by_year.csv"), encoding="utf-8-sig")
    pd.set_option("display.width", 260)
    print(res.round(3).to_string(index=False))
    print(corr)

    # H1 단독 장기(1997~2026, 이전 결과 파일) — E 비중만 바꾼 위험 조절 비교
    t = pd.read_csv(os.path.join(ROOT, "results", "arena2", "final", "trades_H1.csv"), index_col=0, parse_dates=True)["net"]
    lr = []
    for lab, w in (("전액", 1.0), ("50%", 0.5)):
        eq = (1 + w * t).cumprod()
        lr.append({"sizing": lab, "trades": len(t), "final_x": eq.iloc[-1], "CAGR_%": (eq.iloc[-1] ** (1 / 29.4) - 1) * 100,
                   "MDD_%": (eq / eq.cummax() - 1).min() * 100})
    hk = pd.Series(half_kelly_weights(t))
    eq = (1 + hk * t).cumprod()
    lr.append({"sizing": "반켈리(확장 창)", "trades": len(t), "final_x": eq.iloc[-1],
               "CAGR_%": (eq.iloc[-1] ** (1 / 29.4) - 1) * 100, "MDD_%": (eq / eq.cummax() - 1).min() * 100,
               "mean_weight": hk.mean()})
    lr = pd.DataFrame(lr)
    lr.to_csv(os.path.join(OUT, "h1_longrun_sizing.csv"), index=False, encoding="utf-8-sig")
    print(lr.round(3).to_string(index=False))
    pd.DataFrame([corr]).to_csv(os.path.join(OUT, "correlation.csv"), index=False)

    # P3 − P2 연도별 차이 (E를 얹은 효과가 해마다 일관된가)
    yd = pd.DataFrame(years)
    diff = (yd["P3 E + H(N=5) 같은 자금"] - yd["P2 H 단독 (N=5)"]) * 100
    print("P3-P2 연도별 %p:", diff.round(2).to_dict(), " 양수 연도", int((diff > 0).sum()), "/", len(diff))
    diff.to_csv(os.path.join(OUT, "p3_minus_p2_by_year.csv"), encoding="utf-8-sig")

    # 10만원 정수 주 시뮬: H 3종목(슬롯 균등) + E(KOSPI200 ETF 정수 주), 같은 현금
    sims = []
    for lab, use_E, use_H in (("H만 3종목", False, True), ("E만", True, False), ("E + H 3종목", True, True)):
        fin, mdd = cash_sim_100k(c, E_raw_trades(), cal, use_E, use_H)
        sims.append({"design": lab, "final": fin, "CAGR_%": ((fin / 100000) ** (1 / 11.75) - 1) * 100, "MDD_%": mdd * 100})
    sims = pd.DataFrame(sims)
    sims.to_csv(os.path.join(OUT, "sim100k.csv"), index=False, encoding="utf-8-sig")
    print(sims.round(2).to_string(index=False))
    print(f"done {time.time() - t0:.0f}s")


def E_raw_trades():
    """E의 날짜별 진입가(시가)·청산가(종가) — 정수 주 시뮬용. 2017-11-21 전 069500, 이후 278530."""
    usc = c4.us_close_series(pd.read_parquet(os.path.join(C4DATA, "IDX_GSPC_1d.parquet")))
    k069 = c4.kr_daily(pd.read_parquet(os.path.join(C4DATA, "069500_KS_1d.parquet")))
    k278 = c4.kr_daily(pd.read_parquet(os.path.join(C4DATA, "278530_KS_1d.parquet")))
    cut = pd.Timestamp("2017-11-21")
    k200 = pd.concat([k069[k069.index < cut], k278[k278.index >= cut]])
    return c4.select(c4.day_frame(k200, usc), "us_le", -0.02)[["open", "close"]]


def cash_sim_100k(c, et, cal, use_E, use_H, slots=3, init=100_000):
    """같은 현금으로 장중 E(ETF 정수 주)와 오버나이트 H(3종목 균등 슬롯, 정수 주)를 번갈아."""
    from engine import TAX, FEE_BUY, FEE_SELL
    from run_closure import SLIP
    hx = c[c["mkt_days"] >= 2].sort_values(["date", "rk"])
    hx = {d: g for d, g in hx.groupby("date")}
    cash, peak, mdd = float(init), float(init), 0.0
    for d in cal:
        if use_E and d in et.index:
            o, cl = et.at[d, "open"], et.at[d, "close"]
            if use_H and d in hx:
                cl = cl * (1 - HALF_TICK_EXIT)
            q = int(cash // (o * (1 + c4.FEE)))
            if q >= 1:
                cash += q * (cl * (1 - c4.FEE) - o * (1 + c4.FEE))
        if use_H and d in hx:
            per, used, pnl = cash / slots, 0, 0.0
            for _, r in hx[d].iterrows():
                if used >= slots:
                    break
                bp = r["close"] * (1 + SLIP) * (1 + FEE_BUY)
                q = int(per // bp)
                if q < 1:
                    continue
                sp = r["n_open"] * (1 - SLIP) * (1 - FEE_SELL - TAX.get(d.year, 0.0020))
                pnl += q * (sp - bp)
                used += 1
            cash += pnl
        peak = max(peak, cash)
        mdd = min(mdd, cash / peak - 1)
    return round(cash), mdd


if __name__ == "__main__":
    main()
