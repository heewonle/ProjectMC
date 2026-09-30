# -*- coding: utf-8 -*-
"""Arena 2 합성본 — 미국 급락 다음날, 거래세 없는 KOSPI200 ETF를 시가 단일가에 사서 종가 단일가에 판다

기반: 후보 4 (src/arena2/cand_4/run.py의 함수를 그대로 불러 쓴다 — us_signal, kr_daily, boot, sim, summarize)
이식:
  후보 1 — 기간별 표, 미국 수익 5분위의 기간별 상관(효과가 국면에 따라 사라지는 과정)
  교차 심사 — 고정 달력 분할(거래 중앙일 분할은 위치에 민감), 5년 이동 창, 일봉↔60분봉 0.2% 불일치 제외
이식하지 않은 것 — 후보 1의 '미국 휴장일에 옛 신호 재사용'(버그), 요일·월말·옵션만기·원/달러 변형(검증에서 붕괴,
  다중검정만 증가) / 후보 2의 시장 폭 B3(59일뿐, 14:00 진입이라 단일가 설계와 시각 불일치 → 전진기록 후보로만)
  / 후보 3의 공시 신호(개별주 거래세, 비용 전에도 -0.58%)

────────────────────────────────────────────────────────────────────────
사전 등록 (2026-09-30, 1997~2008 데이터의 결과를 보기 전에 적음)
  교차 심사가 후보 4 결과를 기간별로 나눠 보니, 미국 ≤ -1%(P)는 2016~2021 한 국면에서만 양수였고
  미국 ≤ -2%(V1)만 2009-2016 / 2016-2021 / 2022-2026 세 구간 모두 양수였다. 이 관찰은 2009~2026 표본에서
  나왔으므로 같은 표본으로 판정하면 사후 선택이다. 그래서 **한 번도 쓰지 않은 1997~2008년**에서 판정한다.

  H1 (주 가설) 미국 S&P500(직전 한국 장 마감 이후 끝난 세션 누적) ≤ -2.0%인 날, 시가 단일가 매수 → 종가 단일가 매도
  H2 (보조)   같은 규칙, ≤ -1.0%
  H3 (대칭)   ≥ +1.0% → 음수여야 한다(미국 급등 다음날 시가 매수는 진다)
  C0          매일
  표본외 데이터: Yahoo ^KS11(KOSPI 지수) 일봉 1997-01-01 ~ 2008-12-31. 이 기간 KOSPI200 ETF가 없거나(2002-10 이전)
    Yahoo에 빠져 있어(069500 2007-02 이전) 지수 시가→종가에서 수수료 0.03%만 뺀 근사를 쓴다(ETF 체결 가능성 가정).
  근사 타당성: 2009~2026 겹치는 기간에 ^KS11과 ETF의 시가→종가 수익 상관·평균 차이를 낸다.
  판정(H1): 표본외 회당 순 > 0 AND 일자 부트스트랩 P(≤0) < 0.05 (주 가설 하나라 보정 없음)
            AND 표본외 앞 6년(1997-2002)·뒤 6년(2003-2008) 모두 양수.
  합격해도 실전 권고는 2009~2026 ETF 결과와 함께 본다.
────────────────────────────────────────────────────────────────────────
출력: results/arena2/final/*.csv, 데이터 results/arena2/final/data/
"""
import os, sys, time, importlib.util
import numpy as np, pandas as pd, requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
OUT = os.path.join(ROOT, "results", "arena2", "final")
DATA = os.path.join(OUT, "data")
C4DATA = os.path.join(ROOT, "results", "arena2", "cand_4", "data")     # 읽기만
A1DATA = os.path.join(ROOT, "results", "arena", "final", "data")        # 읽기만 (278530 60분봉)
os.makedirs(DATA, exist_ok=True)

spec = importlib.util.spec_from_file_location("c4", os.path.join(ROOT, "src", "arena2", "cand_4", "run.py"))
c4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c4)

FEE = c4.FEE
OOS = ("1997-01-01", "2008-12-31")
THR = {"H1 미국 ≤ -2%": ("us_le", -0.02), "H2 미국 ≤ -1%": ("us_le", -0.01),
       "H3 미국 ≥ +1% (대칭)": ("us_ge", 0.01), "C0 매일": ("all", None)}
PERIODS = [("1997-2008 (표본외)", "1997-01-01", "2008-12-31"), ("2009 ~ 2016-09", "2009-01-01", "2016-09-30"),
           ("2016-10 ~ 2021", "2016-10-01", "2021-12-31"), ("2022 ~ 2026-09", "2022-01-01", "2026-09-30"),
           ("2022 ~ 2025 (2026 제외)", "2022-01-01", "2025-12-31")]


def yahoo_index(sym):
    p = os.path.join(DATA, sym.replace("^", "IDX_") + "_1d.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    j = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
                     params={"period1": 0, "period2": int(time.time()), "interval": "1d"},
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=60).json()["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    dt = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert(j["meta"]["exchangeTimezoneName"]).tz_localize(None)
    f = pd.DataFrame({"dt": dt, "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
                      "volume": q["volume"]})
    f.to_parquet(p, index=False)
    return f


def index_daily(raw):
    """지수 일봉: 거래량 조건 없이(지수는 거래량 결측이 흔함) 시가·종가만. 공백 규칙은 후보 4와 같다."""
    d = raw.dropna(subset=["open", "close"]).copy()
    d = d[(d["open"] > 0) & (d["close"] > 0)]
    d["date"] = d["dt"].dt.normalize()
    d = d.drop_duplicates("date", keep="last").sort_values("date").set_index("date")
    d = d[d.index <= c4.END]
    d["prev_close"] = d["close"].shift(1)
    d["prev2_close"] = d["close"].shift(2)
    d["prev_date"] = pd.Series(d.index, index=d.index).shift(1)
    gap = (pd.Series(d.index, index=d.index) - d["prev_date"]).dt.days
    d.loc[gap > c4.GAP_DAYS, ["prev_close", "prev2_close", "prev_date"]] = np.nan
    return d[["open", "high", "low", "close", "prev_close", "prev2_close", "prev_date"]]


def etf_series():
    """후보 4와 같은 이음: 278530 상장(2017-11-21) 전은 069500. + 60분봉이 있는 기간은 0.2% 불일치일 제외(심사 지적)."""
    k069 = c4.kr_daily(pd.read_parquet(os.path.join(C4DATA, "069500_KS_1d.parquet")))
    k278 = c4.kr_daily(pd.read_parquet(os.path.join(C4DATA, "278530_KS_1d.parquet")))
    cut = pd.Timestamp("2017-11-21")
    e = pd.concat([k069[k069.index < cut].assign(code="069500"), k278[k278.index >= cut].assign(code="278530")])
    h = pd.read_parquet(os.path.join(A1DATA, "278530_60m.parquet"))
    h["date"] = h["dt"].dt.normalize()
    first = h.sort_values("dt").groupby("date")["open"].first()
    j = e.join(first.rename("h_open"), how="left")
    bad = (j["h_open"].notna()) & ((j["open"] / j["h_open"] - 1).abs() > 0.002)
    return e[~bad.to_numpy()], int(bad.sum())


def frame(k, usc):
    return c4.day_frame(k, usc)


def row(name, x, **kw):
    r = c4.summarize(name, x, **kw) if len(x) >= 3 else {"variant": name, "n": len(x)}
    return r


def selftest():
    # 1) 지수 로더의 공백 규칙
    raw = pd.DataFrame({"dt": pd.to_datetime(["2000-01-03", "2000-01-04", "2000-02-01"]), "open": [1, 2, 3],
                        "high": [1, 2, 3], "low": [1, 2, 3], "close": [1, 2, 3], "volume": [np.nan] * 3})
    d = index_daily(raw)
    assert d.loc["2000-01-04", "prev_close"] == 1 and np.isnan(d.loc["2000-02-01", "prev_close"])
    # 2) 룩어헤드 교란: D 이후 미국 세션과 D의 한국 가격을 바꿔도 D의 신호는 불변
    us = pd.Series([100, 97, 96, 120.0], index=pd.to_datetime(["2000-01-05", "2000-01-06", "2000-01-07", "2000-01-10"]))
    kd = pd.to_datetime(["2000-01-07", "2000-01-10"])
    s1 = c4.us_signal(kd, pd.to_datetime(["2000-01-06", "2000-01-07"]), us)
    us2 = us.copy(); us2.loc["2000-01-10"] = 1.0                        # 한국 1/10 이후(미국 날짜 ≥ D) 변경
    s2 = c4.us_signal(kd, pd.to_datetime(["2000-01-06", "2000-01-07"]), us2)
    assert np.allclose(s1, s2) and abs(s1[0] - (97 / 100 - 1)) < 1e-12 and abs(s1[1] - (96 / 97 - 1)) < 1e-12
    print("selftest OK (3 checks)")


def main():
    t0 = time.time()
    selftest()
    usc = c4.us_close_series(pd.read_parquet(os.path.join(C4DATA, "IDX_GSPC_1d.parquet")))
    ks11 = index_daily(yahoo_index("^KS11"))
    etf, nbad = etf_series()
    fx_i, fx_e = frame(ks11, usc), frame(etf, usc)
    print(f"^KS11 {ks11.index.min().date()}~{ks11.index.max().date()}, ETF {etf.index.min().date()}~ (불일치 제외 {nbad}일)")

    # 근사 타당성: 겹치는 기간 지수 vs ETF 시가→종가
    ov = pd.DataFrame({"idx": fx_i["gross"], "etf": fx_e["gross"]}).dropna()
    ov = ov[ov.index >= "2009-04-01"]
    prox = {"days": len(ov), "corr": ov.corr().iloc[0, 1], "mean_idx_%": ov["idx"].mean() * 100,
            "mean_etf_%": ov["etf"].mean() * 100, "mean_abs_diff_%p": (ov["idx"] - ov["etf"]).abs().mean() * 100}
    pd.DataFrame([prox]).to_csv(os.path.join(OUT, "proxy_check.csv"), index=False)
    print("[근사 타당성]", {k: round(v, 4) for k, v in prox.items()})

    rows = []
    # 주 판정: 표본외 1997-2008 (지수)
    oos = fx_i[(fx_i.index >= OOS[0]) & (fx_i.index <= OOS[1])]
    for nm, (kind, th) in THR.items():
        x = c4.select(oos, kind, th)
        r = row(nm, x, alpha=0.05)
        r["tier"] = "표본외 1997-2008 (^KS11 근사)"
        for lab, a, b in (("1997-2002", "1997-01-01", "2002-12-31"), ("2003-2008", "2003-01-01", "2008-12-31")):
            xx = c4.add_net(x[(x.index >= a) & (x.index <= b)])
            r[f"{lab}_n"], r[f"{lab}_%"] = len(xx), (xx["net"].mean() * 100 if len(xx) else np.nan)
        if nm.startswith("H1"):
            r["verdict_pass"] = bool(r.get("net_mean_%", -1) > 0 and r.get("p_le0", 1) < 0.05
                                     and r["1997-2002_%"] > 0 and r["2003-2008_%"] > 0)
        rows.append(r)
    # 같은 규칙, 2009-2026 지수(근사가 ETF와 같은 답을 주는지)와 ETF(실제 체결 가능)
    for tier, fx, a in (("2009-2026 (^KS11 근사)", fx_i, "2009-04-01"), ("2009-2026 (ETF 실제)", fx_e, "2009-04-01")):
        f = fx[fx.index >= a]
        for nm, (kind, th) in THR.items():
            r = row(nm, c4.select(f, kind, th), alpha=0.05)
            r["tier"] = tier
            rows.append(r)
    res = pd.DataFrame(rows)
    cols = ["tier", "variant", "n", "win_rate", "gross_mean_%", "net_mean_%", "ci_lo_%", "ci_hi_%", "p_le0",
            "1997-2002_n", "1997-2002_%", "2003-2008_n", "2003-2008_%", "sim_final", "sim_mdd_%", "verdict_pass"]
    res = res[[c for c in cols if c in res.columns]]
    res.to_csv(os.path.join(OUT, "summary.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(res.round(4).to_string(index=False))

    # (후보 1·심사 이식) 기간별 표 — 지수(1997-2008)는 근사, 이후는 ETF
    pr = []
    for lab, a, b in PERIODS:
        fx = fx_i if a < "2009" else fx_e
        f = fx[(fx.index >= a) & (fx.index <= b)]
        for nm, (kind, th) in THR.items():
            x = c4.add_net(c4.select(f, kind, th))
            if len(x) >= 3:
                lo, hi, p0 = c4.boot(x["net"].to_numpy(), x.index.values)
            else:
                lo = hi = p0 = np.nan
            pr.append({"period": lab, "variant": nm, "n": len(x), "net_mean_%": x["net"].mean() * 100 if len(x) else np.nan,
                       "ci_lo_%": lo * 100, "ci_hi_%": hi * 100, "p_le0": p0})
        g = f.dropna(subset=["us"])
        pr.append({"period": lab, "variant": "corr(미국, 시가→종가)", "n": len(g),
                   "net_mean_%": np.corrcoef(g["us"], g["gross"])[0, 1]})
    pr = pd.DataFrame(pr)
    pr.to_csv(os.path.join(OUT, "by_period.csv"), index=False, encoding="utf-8-sig")
    print(pr.round(4).to_string(index=False))

    # 5년 이동 창 (H1), 지수 1997-2008 + ETF 2009~
    ser = pd.concat([c4.add_net(c4.select(fx_i[fx_i.index < "2009-01-01"], "us_le", -0.02)),
                     c4.add_net(c4.select(fx_e[fx_e.index >= "2009-04-01"], "us_le", -0.02))])
    roll = []
    for y in range(1997, 2023):
        w = ser[(ser.index >= f"{y}-01-01") & (ser.index <= f"{y+4}-12-31")]
        roll.append({"window": f"{y}-{y+4}", "n": len(w), "net_mean_%": w["net"].mean() * 100 if len(w) else np.nan})
    roll = pd.DataFrame(roll)
    roll.to_csv(os.path.join(OUT, "rolling5y_H1.csv"), index=False)
    print(roll.round(3).to_string(index=False))
    ser[["us", "open", "close", "gross", "net"]].to_csv(os.path.join(OUT, "trades_H1.csv"), encoding="utf-8-sig")
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
