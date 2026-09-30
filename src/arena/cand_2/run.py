# -*- coding: utf-8 -*-
"""Arena 후보 2 — 코스닥150 ETF 마감 30분 모멘텀 스캘핑 (롱 온리, 10만원).

설계 한 줄: 14:00까지 KOSDAQ150이 전일 종가보다 올라 있으면 15:00에 KODEX 코스닥150(229200)을
시장가로 사서 15:30 종가 단일가에 판다. 그 외 날은 쉰다.

근거(결과를 보기 전에 적음)
  - 개별 주식 스캘핑은 매도 증권거래세 0.20% 때문에 왕복 ≈0.35%를 낸다(SCALPING*.md). 국내 주식형 ETF는
    매도 거래세가 없어 왕복 = 수수료 0.03% + 진입 반틱뿐이다. 청산을 종가 단일가로 하면 청산 스프레드도 0.
  - 롱 온리 개인이 받을 수 있는 건 절대 수익뿐이므로 신호는 '시장 전체 방향'이어야 한다(상대 신호 X).
  - 지수 수준에서 장 마감 무렵의 방향을 정하는 구조적 수요가 알려져 있다: 레버리지·인버스 ETF의
    일일 재조정은 그날 수익률과 같은 방향으로 장 마감 무렵 매매를 만든다(Cheng & Madhavan 2009),
    장중 모멘텀(Gao-Han-Li-Zhou 2018: 첫 30분·끝에서 두 번째 30분 → 마지막 30분).
    코스닥150은 레버리지(233740)·인버스2X(251340) ETF의 거래 규모가 지수 규모 대비 커서 이 수요가
    KOSPI200보다 상대적으로 크다고 보고 주 대상으로 정했다.
  - 10만원 제약: KODEX 200(069500)·KODEX 레버리지(122630)는 1주에 10만원이 넘어 살 수 없다(2026-09 실측
    ≈109,500·≈110,000원). 229200은 ≈14,500원이라 6주 가능. 레버리지·인버스2X는 개인 기본예탁금·사전교육
    규제 대상이라 10만원 계좌의 기본 상품이 될 수 없다.

체결 규칙 (룩어헤드 없음)
  신호   : 전일 KRX 종가(Yahoo 일봉 종가 = 15:30 단일가) → 14:00 가격(60분봉 13:00봉 종가) 수익률 > 0
  진입   : 15:00 가격(60분봉 14:00봉 종가 = 5분봉 14:55봉 종가 = 1분봉 15:00봉 시가) + 0.5틱, 수수료 0.015%.
           신호 확정(14:00) 뒤 1시간 지난 가격이다.
  청산   : 당일 15:30 종가 단일가(일봉 종가). 스프레드 0, 수수료 0.015%, 거래세 0(국내 주식형 ETF).
  호가   : ETF 2,000원 미만 1원, 이상 5원.
  상한가 : 진입가가 전일 종가×1.29 이상이면 매수 불가로 건너뜀(ETF 가격제한폭 ±30%).

판정 기준 (고정)
  주 설계 P 하나만 판정한다: 60분봉 전 기간(≈2년)에서 회당 순손익 > 0, 일자 부트스트랩 P(≤0) < 0.05,
  전반·후반 모두 양수. 변형 V1~V8은 모두 공개하며, 참고로 9개 전체에 본페로니(0.05/9)도 적는다.
  60분봉 앞 절반(설계) / 뒤 절반(검증)을 따로 보고한다 — 파라미터를 튜닝하지 않았으므로 판정은 전 기간이지만,
  뒤 절반만의 결과도 표에 있다. 5분봉 59일·1분봉 7일은 같은 날짜의 해상도·체결가 확인용이다.
"""
import os, sys, json, time
import numpy as np, pandas as pd, requests

# ── 고정 파라미터 (결과를 보기 전에 고정) ───────────────────────────────
PRIMARY = "229200"          # KODEX 코스닥150
ALT_ETF = "278530"          # KODEX 200 TR (KOSPI200, 10만원으로 살 수 있는 가격대) — 변형 V3
SIG_HM = 1400               # 신호 확정 시각 (전일 종가 → 14:00)
ENT_HM = 1500               # 진입 시각
THRESH = 0.0                # 신호 문턱: 전일 종가 대비 > 0
SLIP_TICK = 0.5             # 진입 시장가 슬리피지(틱)
FEE = 0.00015               # 위탁수수료 편도
TAX_ETF = 0.0               # 국내 주식형 ETF 매도 거래세 없음
LIMIT_BAND = 0.29           # 진입가 ≥ 전일종가×(1+0.29) 이면 상한가 근접 → 매수 불가
CAPITAL = 100_000
END_DATE = "2026-09-29"     # 9/30은 수집 당일이라 제외 (브리프 데이터 기준과 맞춤)
BOOT_N = 10_000
SEED = 7
N_VARIANTS = 9

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "results", "arena", "cand_2")
DATA = os.path.join(OUT, "data")
H = {"User-Agent": "Mozilla/5.0"}


def etf_tick(p):
    return np.where(np.asarray(p, float) < 2000, 1.0, 5.0)


# ── 데이터 수집 (캐시) ──────────────────────────────────────────────────

def _get(url, params):
    for i in range(4):
        try:
            r = requests.get(url, params=params, headers=H, timeout=30)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(1 + i)
    raise RuntimeError(url)


def yahoo(code, interval, **params):
    path = os.path.join(DATA, f"yahoo_{code}_{interval}.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    j = _get(f"https://query1.finance.yahoo.com/v8/finance/chart/{code}.KS", dict(interval=interval, **params))
    res = j["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    dt = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert("Asia/Seoul").tz_localize(None)
    d = pd.DataFrame({"dt": dt, "open": q["open"], "high": q["high"], "low": q["low"],
                      "close": q["close"], "volume": q["volume"]}).dropna(subset=["open", "close"])
    d.to_parquet(path, index=False)
    return d


def naver_1m(code):
    path = os.path.join(DATA, f"naver_{code}_1m.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    j = _get(f"https://api.stock.naver.com/chart/domestic/item/{code}/minute",
             {"startDateTime": "202609010900", "endDateTime": "202609302000"})
    d = pd.DataFrame(j).rename(columns={"localDateTime": "dt", "openPrice": "open", "highPrice": "high",
                                        "lowPrice": "low", "currentPrice": "close"})
    d["dt"] = pd.to_datetime(d["dt"], format="%Y%m%d%H%M%S")
    d = d[["dt", "open", "high", "low", "close"]]
    d.to_parquet(path, index=False)
    return d


def load(code):
    p1 = int(pd.Timestamp("2014-01-01").timestamp())
    p2 = int(pd.Timestamp("2026-10-01").timestamp())
    daily = yahoo(code, "1d", period1=p1, period2=p2)
    daily["date"] = daily["dt"].dt.normalize()
    daily = daily[(daily["open"] > 0) & (daily["date"] <= END_DATE)].drop_duplicates("date", keep="last")
    daily = daily.sort_values("date").reset_index(drop=True)
    daily["prev_close"] = daily["close"].shift(1)
    h60 = yahoo(code, "60m", range="2y")
    m5 = yahoo(code, "5m", range="60d")
    m1 = naver_1m(code)
    for x in (h60, m5, m1):
        x["date"] = x["dt"].dt.normalize()
        x["hm"] = x["dt"].dt.hour * 100 + x["dt"].dt.minute
    return daily, h60[h60["date"] <= END_DATE], m5[m5["date"] <= END_DATE], m1[m1["date"] <= END_DATE]


# ── 일별 체결 테이블 ─────────────────────────────────────────────────────
# 해상도마다 '가격 at 시각 T'를 정의한다. 봉 라벨은 시작 시각이다.
#   60분봉: T시 가격 = (T-1)시 봉 종가.   5분봉: T 가격 = T-5분 봉 종가.   1분봉: T 가격 = T분 봉 시가.
#   15:00 진입가 = 60m 14:00봉 종가 = 5m 14:55봉 종가 = 1m 15:00봉 시가 (모두 신호 확정 14:00 이후)

def price_at(bars, hm, tier):
    b = bars.set_index(["date", "hm"])
    if tier == "60m":
        key = (hm // 100 - 1) * 100
        s = bars[bars["hm"] == key].set_index("date")["close"]
    elif tier == "5m":
        h, m = divmod(hm, 100)
        t = h * 60 + m - 5
        s = bars[bars["hm"] == (t // 60) * 100 + t % 60].set_index("date")["close"]
    else:  # 1m
        s = bars[bars["hm"] == hm].set_index("date")["open"]
    return s


def day_table(daily, bars, tier):
    d = daily.set_index("date")[["open", "close", "prev_close"]].copy()
    d["p_sig"] = price_at(bars, SIG_HM, tier)
    d["p_ent"] = price_at(bars, ENT_HM, tier)
    d["p_10"] = price_at(bars, 1000, tier)
    if tier == "1m":   # 1분봉은 15:30 단일가 봉이 있다 → 일봉 종가 대조용
        d["c1530"] = bars[bars["hm"] == 1530].set_index("date")["close"]
    d = d.dropna(subset=["p_sig", "p_ent", "close", "prev_close"])
    return d


# ── 체결 엔진 ────────────────────────────────────────────────────────────

def trade(d, signal, slip=SLIP_TICK):
    """signal: 불리언 Series(날짜). 진입 15:00 + slip틱, 청산 종가 단일가(스프레드 0). 반환: 거래표."""
    x = d[signal.reindex(d.index).fillna(False).astype(bool)].copy()
    locked = x["p_ent"] >= x["prev_close"] * (1 + LIMIT_BAND)
    x = x[~locked]
    x["ent"] = x["p_ent"] + slip * etf_tick(x["p_ent"])
    x["ext"] = x["close"]
    x["gross"] = x["ext"] / x["ent"] - 1
    x["net"] = x["ext"] * (1 - FEE - TAX_ETF) / (x["ent"] * (1 + FEE)) - 1
    return x


def trade_oc(daily):
    """변형 V8: 시가 단일가 매수 → 종가 단일가 매도(두 번 다 스프레드 0)."""
    x = daily.dropna(subset=["prev_close"]).set_index("date").copy()
    x = x[(x["open"] > 0) & (x["high"] >= x["low"])]
    x = x[x["open"] < x["prev_close"] * (1 + LIMIT_BAND)]
    x["ent"], x["ext"] = x["open"], x["close"]
    x["gross"] = x["ext"] / x["ent"] - 1
    x["net"] = x["ext"] * (1 - FEE - TAX_ETF) / (x["ent"] * (1 + FEE)) - 1
    return x


def sim(x, capital=CAPITAL):
    """10만원 순차 매매: 하루 1회, 정수 주, 원 단위 수수료(버림 없이 실수)."""
    cash = float(capital)
    peak, mdd, held = cash, 0.0, []
    for _, r in x.iterrows():
        q = int(cash // (r["ent"] * (1 + FEE)))
        if q < 1:
            continue
        cash += q * (r["ext"] * (1 - FEE - TAX_ETF) - r["ent"] * (1 + FEE))
        held.append(q * r["ent"] / (cash))
        peak = max(peak, cash)
        mdd = min(mdd, cash / peak - 1)
    return cash, mdd, (np.mean(held) if held else np.nan)


def stats(name, tier, x, rng_seed=SEED):
    n = len(x)
    if n == 0:
        return {"variant": name, "tier": tier, "n": 0}
    net = x["net"].to_numpy()
    dates = x.index.to_numpy()
    # 일자 부트스트랩 (하루 1거래라 일자 = 거래지만, 규칙대로 날짜 단위로 뽑는다)
    g = pd.DataFrame({"d": dates, "x": net}).groupby("d")["x"].agg(["sum", "size"])
    rng = np.random.default_rng(rng_seed)
    k = rng.integers(0, len(g), (BOOT_N, len(g)))
    bs = g["sum"].to_numpy()[k].sum(1) / g["size"].to_numpy()[k].sum(1)
    half = n // 2
    fin, mdd, expo = sim(x)
    return {"variant": name, "tier": tier, "n": n, "days": g.shape[0],
            "start": str(pd.Timestamp(dates[0]).date()), "end": str(pd.Timestamp(dates[-1]).date()),
            "hit": (net > 0).mean(), "gross": x["gross"].mean(), "net": net.mean(),
            "median": np.median(net), "sd": net.std(ddof=1) if n > 1 else np.nan,
            "t": net.mean() / (net.std(ddof=1) / np.sqrt(n)) if n > 2 else np.nan,
            "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5), "p_le0": (bs <= 0).mean(),
            "h1": net[:half].mean() if half else np.nan, "h2": net[half:].mean(),
            "sim_final": round(fin), "sim_mdd": mdd, "sim_expo": expo}


# ── 합성 검증 ────────────────────────────────────────────────────────────

def selftest():
    dates = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"])
    daily = pd.DataFrame({"date": dates, "dt": dates, "open": [3000.0, 3000, 3000, 3000],
                          "high": [3100.0, 3100, 3100, 3100], "low": [2900.0, 2900, 2900, 2900],
                          "close": [3000.0, 3030, 2990, 3000], "volume": 1})
    daily["prev_close"] = daily["close"].shift(1)
    rows = []
    # 60분봉: (hm, close). 13:00봉 종가 = 14:00 가격, 14:00봉 종가 = 15:00 가격
    spec = {dates[1]: {1300: 3010, 1400: 3020},   # 신호 +0.33% → 진입 3020+2.5, 청산 3030
            dates[2]: {1300: 2990, 1400: 3100},   # 14:00엔 음수 → 15:00에 올라도 거래 없음(룩어헤드 방지)
            dates[3]: {1300: 3001, 1400: 2995}}   # 신호 양수 → 진입 2995+2.5, 청산 3000
    for dte, sp in spec.items():
        for hm, c in sp.items():
            rows.append({"dt": dte + pd.Timedelta(hours=hm // 100), "open": c, "high": c, "low": c,
                         "close": c, "volume": 1, "date": dte, "hm": hm})
    bars = pd.DataFrame(rows)
    d = day_table(daily, bars, "60m")
    x = trade(d, d["p_sig"] / d["prev_close"] - 1 > THRESH)
    assert list(x.index) == [dates[1], dates[3]], x.index
    e = 3020 + 0.5 * 5
    assert abs(x.loc[dates[1], "net"] - (3030 * (1 - FEE) / (e * (1 + FEE)) - 1)) < 1e-12
    assert abs(x.loc[dates[3], "gross"] - (3000 / 2997.5 - 1)) < 1e-12
    # 틱: 2,000원 미만 1원
    assert etf_tick([1999])[0] == 1 and etf_tick([2000])[0] == 5
    # 상한가 근접 진입 차단
    d2 = d.copy()
    d2.loc[dates[1], "p_ent"] = 3030 * 1.295
    assert dates[1] not in trade(d2, d2["p_sig"] > 0).index
    # 10만원 시뮬: 첫 거래 q = floor(100000/(3022.5*1.00015)) = 33
    fin, _, _ = sim(x)
    q1 = int(100000 // (e * (1 + FEE)))
    c1 = 100000 + q1 * (3030 * (1 - FEE) - e * (1 + FEE))
    q2 = int(c1 // (2997.5 * (1 + FEE)))
    c2 = c1 + q2 * (3000 * (1 - FEE) - 2997.5 * (1 + FEE))
    assert q1 == 33 and abs(fin - c2) < 1e-6, (q1, fin, c2)
    # 5분봉 시각 변환: 15:00 가격 = 14:55봉 종가
    b5 = pd.DataFrame({"date": [dates[1]] * 2, "hm": [1455, 1355], "close": [7.0, 6.0], "open": [1.0, 1.0]})
    assert price_at(b5, 1500, "5m").iloc[0] == 7.0 and price_at(b5, 1400, "5m").iloc[0] == 6.0
    print("selftest OK")


# ── 실행 ────────────────────────────────────────────────────────────────

def main():
    os.makedirs(DATA, exist_ok=True)
    selftest()
    rows, checks = [], []
    tables = {}
    for code in (PRIMARY, ALT_ETF):
        daily, h60, m5, m1 = load(code)
        for tier, bars in (("60m", h60), ("5m", m5), ("1m", m1)):
            tables[(code, tier)] = day_table(daily, bars, tier)
        tables[(code, "1d")] = daily
    # 데이터 정합성: 해상도 간 15:00 가격 일치, 일봉 종가 = 1분봉 15:30 단일가
    for code in (PRIMARY, ALT_ETF):
        a, b, c = tables[(code, "60m")], tables[(code, "5m")], tables[(code, "1m")]
        j = a[["p_ent", "p_sig"]].join(b[["p_ent", "p_sig"]], rsuffix="_5m", how="inner")
        j2 = a[["p_ent", "close"]].join(c[["p_ent", "c1530", "close"]], rsuffix="_1m", how="inner")
        checks.append({"code": code, "days_60m": len(a), "days_5m": len(b), "days_1m": len(c),
                       "p15_60m_eq_5m": (np.abs(j["p_ent"] / j["p_ent_5m"] - 1) < 1e-9).mean(),
                       "p14_60m_eq_5m": (np.abs(j["p_sig"] / j["p_sig_5m"] - 1) < 1e-9).mean(),
                       "p15_60m_vs_1m_open_mad": np.abs(j2["p_ent"] / j2["p_ent_1m"] - 1).mean(),
                       "close_eq_1m_1530": (np.abs(j2["close"] / j2["c1530"] - 1) < 1e-9).mean(),
                       "n_1m_overlap": len(j2)})
    pd.DataFrame(checks).to_csv(os.path.join(OUT, "data_checks.csv"), index=False)

    trades = []
    def run(name, tier, x):
        rows.append(stats(name, tier, x))
        if len(x):
            y = x[["prev_close", "p_sig", "ent", "ext", "gross", "net"]].copy() if "p_sig" in x else \
                x[["prev_close", "ent", "ext", "gross", "net"]].copy()
            y["variant"], y["tier"] = name, tier
            trades.append(y.reset_index())

    for tier in ("60m", "5m", "1m"):
        d = tables[(PRIMARY, tier)]
        sig = d["p_sig"] / d["prev_close"] - 1
        run("P  주 설계: 코스닥150 14시 상승 → 15:00 매수·종가 매도", tier, trade(d, sig > THRESH))
        run("V1 무조건 매일 15:00 매수 (대조군)", tier, trade(d, sig == sig))
        run("V2 반대편: 14시 하락일에 매수", tier, trade(d, sig <= THRESH))
        run("V4 첫 1시간 신호(전일종가→10:00 > 0)", tier, trade(d, d["p_10"] / d["prev_close"] - 1 > THRESH))
        run("V5 P + 진입 1틱 슬리피지", tier, trade(d, sig > THRESH, slip=1.0))
        run("V6 P + 슬리피지 0 (지정가 가정 상한)", tier, trade(d, sig > THRESH, slip=0.0))
        run("V7 P + 강한 신호만(>+1%)", tier, trade(d, sig > 0.01))
        a = tables[(ALT_ETF, tier)]
        s2 = a["p_sig"] / a["prev_close"] - 1
        run("V3 KODEX 200 TR 동일 규칙", tier, trade(a, s2 > THRESH))
    for code, nm in ((PRIMARY, "V8 시가 단일가→종가 단일가 매일 (코스닥150)"),
                     (ALT_ETF, "V8b 시가 단일가→종가 단일가 매일 (KODEX 200 TR)")):
        x = trade_oc(tables[(code, "1d")])
        run(nm + " 전 기간", "1d", x)
        run(nm + " 60분봉 기간", "1d", x[x.index >= tables[(PRIMARY, "60m")].index.min()])

    # 60분봉 설계(앞 절반)·검증(뒤 절반) — 날짜 기준
    d = tables[(PRIMARY, "60m")]
    mid = d.index[len(d) // 2]
    sig = d["p_sig"] / d["prev_close"] - 1
    for lab, m in (("설계 앞 절반", d.index < mid), ("검증 뒤 절반", d.index >= mid)):
        dd, ss = d[m], sig[m]
        run(f"P  [{lab}]", "60m", trade(dd, ss > THRESH))
        run(f"V1 [{lab}]", "60m", trade(dd, ss == ss))
        run(f"V2 [{lab}]", "60m", trade(dd, ss <= THRESH))   # 사후 관찰(역추세) — 검증 뒤 절반에서 확인용

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "summary.csv"), index=False, encoding="utf-8-sig")
    pd.concat(trades).to_csv(os.path.join(OUT, "trades.csv"), index=False, encoding="utf-8-sig")

    # 분해: 무조건 대비 신호의 조건부 차이(같은 날짜 집합 안에서) — 60분봉
    x_all = trade(d, sig == sig)
    x_all["up"] = sig.reindex(x_all.index) > THRESH
    diff = x_all.groupby("up")["gross"].agg(["mean", "size"])
    rng = np.random.default_rng(SEED)
    g = x_all["gross"].to_numpy(); u = x_all["up"].to_numpy()
    k = rng.integers(0, len(g), (BOOT_N, len(g)))
    gu, uu = g[k], u[k]
    dd_ = (gu * uu).sum(1) / uu.sum(1) - (gu * ~uu).sum(1) / (~uu).sum(1)
    dec = {"up_mean_gross": diff.loc[True, "mean"], "down_mean_gross": diff.loc[False, "mean"],
           "n_up": int(diff.loc[True, "size"]), "n_down": int(diff.loc[False, "size"]),
           "diff": diff.loc[True, "mean"] - diff.loc[False, "mean"],
           "diff_ci_lo": np.percentile(dd_, 2.5), "diff_ci_hi": np.percentile(dd_, 97.5),
           "cost_roundtrip_mean": (x_all["gross"] - x_all["net"]).mean(),
           "corr_sig_last": np.corrcoef(sig.reindex(x_all.index), x_all["gross"])[0, 1]}
    pd.DataFrame([dec]).to_csv(os.path.join(OUT, "decomposition.csv"), index=False)

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 48)
    cols = ["variant", "tier", "n", "hit", "gross", "net", "ci_lo", "ci_hi", "p_le0", "h1", "h2", "sim_final"]
    print(pd.DataFrame(checks).to_string())
    print(res[cols].to_string(float_format=lambda v: f"{v:.4f}"))
    print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in dec.items()}, ensure_ascii=False))
    p = res[(res["variant"].str.startswith("P  주")) & (res["tier"] == "60m")].iloc[0]
    ok = (p["net"] > 0) and (p["p_le0"] < 0.05) and (p["h1"] > 0) and (p["h2"] > 0)
    print("판정:", "통과" if ok else "불통과", f"(net {p['net']:.4%}, P(≤0) {p['p_le0']:.3f}, "
          f"전반 {p['h1']:.4%} / 후반 {p['h2']:.4%}, 본페로니 문턱 {0.05 / N_VARIANTS:.4f})")


if __name__ == "__main__":
    main()
