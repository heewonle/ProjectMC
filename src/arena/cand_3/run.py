# -*- coding: utf-8 -*-
"""Arena 후보 3 — 거래세 없는 지수 ETF로 '장 마감 30분' 장중 모멘텀 스캘핑.

설계 근거 (결과를 보기 전에 적었다)
  - 기존 3개 문서의 결론: 개별주 스캘핑은 신호 엣지(최대 +0.17~0.29%p, 그것도 상대값)가
    왕복 비용 ≈0.35%(거래세 0.20%가 절반 이상)를 못 넘는다.
  - 비용 벽을 낮출 수 있는 유일한 레버는 상품이다. 국내 주식형 ETF는 매도 거래세가 없고
    KOSPI200 ETF 호가 1틱(5원)은 4만원대에서 0.013%다. 종가 단일가 청산은 스프레드 0.
    → 왕복 ≈ 수수료 0.03% + 반 틱 0.006% ≈ 0.036%. 개별주의 1/10.
  - 신호는 데이터에서 찾지 않고 문헌에서 가져왔다: 시장 장중 모멘텀
    (Gao, Han, Li, Zhou 2018 JFE — 첫 30분 수익(전일 종가 기준)이 마지막 30분 수익을 예측).
    개별주 상대 신호가 아니라 **지수 자체의 절대 방향**이므로 롱 온리로 받을 수 있다.
  - KODEX 200(069500)은 현재 약 11만원 → 10만원으로 1주도 못 산다.
    같은 KOSPI200을 추종하는 KODEX 200TR(278530, 약 4만원, 일 거래대금 약 300억)을 쓴다.

주 규칙 P (고정 파라미터)
  종목     : 278530 KODEX 200TR (KOSPI200 1배, 분배금 재투자형 → 장중 가격엔 무관)
  신호     : r_am = P(10:00) / 전일 KRX 종가 - 1.  P(10:00) = 60분봉 09:00 봉 종가.
             r_am > 0 이면 그날 매수. (임계값 0, 튜닝 없음)
  진입     : 15:00 시장가 매수. 체결가 = 60분봉 14:00 봉 종가(15:00 직전 체결가) + 0.5틱.
             신호 확정(10:00) 이후 5시간 뒤의 가격이므로 룩어헤드 없음.
  청산     : 당일 종가 단일가(15:20~15:30 동시호가, KRX 종가 = Yahoo 일봉 close). 스프레드 0.
  손절·익절: 없음(보유 30분, 지수 1배).
  비용     : 수수료 매수·매도 각 0.015%, 증권거래세 0(ETF), 호가단위 2,000원 미만 1원 / 이상 5원.
  상한가   : 진입가 ≥ 전일 종가 × 1.295 이면 매수 불가(ETF에 사실상 해당 없음, 규칙상 둔다).

사전 등록한 변형 (모두 보고, 다중검정 5개)
  C0  대조군: 278530, 조건 없이 매일 15:00 매수 → 종가
  V1  229200 KODEX 코스닥150 (약 1.4만원), 자기 r_am > 0
  V2  양방향 롱 온리: r_am > 0 이면 278530, r_am < 0 이면 114800 KODEX 인버스(1배)를 15:00 매수 → 종가
  V3  278530, r_am > 0, 진입을 14:00(60분봉 14:00 봉 시가)로 앞당김 → 종가 (보유 90분)
  R   069500 KODEX 200, 주 규칙 — 데이터 견고성 확인용(현재 10만원으로 매수 불가, 시뮬 제외)
  슬리피지 민감도: 0 / 0.5(기본) / 1틱.

데이터 층
  H  Yahoo 60분봉 730일(2023-09~2026-09-29) — 주 판정. 앞 절반(설계) / 뒤 절반(검증).
  M5 Yahoo 5분봉 59일(2026-07-03~09-29) — 같은 규칙, 신호 09:55 봉 종가, 진입 14:55 봉 종가.
  M1 네이버 1분봉 6일(2026-09-18~29) — 방향 확인. 신호 09:59 봉 종가, 진입 15:00 봉 시가(다음 봉),
     청산 15:30 봉(종가 단일가).
  9/30은 수집 당일이라 제외. 일봉 시가와 60분봉 09:00 시가가 0.2% 넘게 어긋나는 날은 제외.

판정 기준(사전): 주 규칙 P가 H 전체에서 일자 부트스트랩 P(≤0) < 0.01(5개 변형 본페로니 0.05/5)
              AND 설계·검증 두 절반 모두 양수 AND M5 부호 같음. 판정은 절대 순수익으로만 한다.
출력: results/arena/cand_3/*.csv, 데이터 캐시 results/arena/cand_3/data/
"""
import os, sys, time, json
import numpy as np, pandas as pd, requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
OUT = os.path.join(ROOT, "results", "arena", "cand_3")
DATA = os.path.join(OUT, "data")
os.makedirs(DATA, exist_ok=True)

# ── 고정 파라미터 ───────────────────────────────────────────────────────────
FEE = 0.00015            # 수수료 편도
TAX_ETF = 0.0            # ETF 매도 거래세 없음
SLIP_BASE = 0.5          # 시장가 1회 반 틱
SLIPS = [0.0, 0.5, 1.0]
THR = 0.0                # r_am 임계값
END = pd.Timestamp("2026-09-29")
MISMATCH = 0.002
LIMIT_UP = 1.295
INIT = 100_000
NBOOT = 10000
CODES = {"278530": "KODEX 200TR", "229200": "KODEX 코스닥150", "114800": "KODEX 인버스", "069500": "KODEX 200"}
UA = {"User-Agent": "Mozilla/5.0"}


def etf_tick(p):
    return np.where(np.asarray(p, float) < 2000, 1.0, 5.0)


def net_ret(ent_mid, ext, slip):
    """시장가 매수(중간 + slip틱) → 종가 단일가 매도(스프레드 0). ETF 거래세 없음."""
    ent = ent_mid + slip * etf_tick(ent_mid)
    return ext * (1 - FEE - TAX_ETF) / (ent * (1 + FEE)) - 1


# ── 데이터 ────────────────────────────────────────────────────────────────
def yahoo(code, interval, rng):
    f = os.path.join(DATA, f"yahoo_{code}_{interval}.parquet")
    if os.path.exists(f):
        return pd.read_parquet(f)
    for t in range(4):
        try:
            r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{code}.KS",
                             params={"range": rng, "interval": interval}, headers=UA, timeout=30)
            j = r.json()["chart"]["result"][0]
            break
        except Exception:
            time.sleep(2 + 3 * t)
    else:
        raise RuntimeError(f"yahoo {code} {interval}")
    q = j["indicators"]["quote"][0]
    df = pd.DataFrame({"dt": pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("Asia/Seoul").tz_localize(None),
                       "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"], "volume": q["volume"]})
    df = df.dropna(subset=["open", "close"]).reset_index(drop=True)
    df.to_parquet(f, index=False)
    return df


def naver_1m(code):
    f = os.path.join(DATA, f"naver_{code}_1m.parquet")
    if os.path.exists(f):
        return pd.read_parquet(f)
    r = requests.get(f"https://api.stock.naver.com/chart/domestic/item/{code}/minute",
                     params={"startDateTime": "202609100900", "endDateTime": "202609301600"}, headers=UA, timeout=30)
    d = pd.DataFrame(r.json()).rename(columns={"localDateTime": "dt", "openPrice": "open", "highPrice": "high",
                                               "lowPrice": "low", "currentPrice": "close"})
    d["dt"] = pd.to_datetime(d["dt"], format="%Y%m%d%H%M%S")
    d = d[["dt", "open", "high", "low", "close"]]
    d.to_parquet(f, index=False)
    return d


def daily(code):
    d = yahoo(code, "1d", "5y").copy()
    d["date"] = d["dt"].dt.normalize()
    d = d.drop_duplicates("date", keep="last").sort_values("date")
    d["pc"] = d["close"].shift(1)               # 전일 KRX 종가(= 15:30 단일가)
    return d.set_index("date")[["open", "close", "pc"]]


# ── 일별 표 (층별) ───────────────────────────────────────────────────────
def day_table(bars, dly, sig_hm, ent_hm, ent_field, first_hm):
    """bars: dt,open,close.  sig_hm 봉 종가 = 신호가격, ent_hm 봉의 ent_field = 진입 중간가격.
    반환: date, pc, p_sig, p_ent, close, r_am, mismatch 여부."""
    b = bars.copy()
    b["date"] = b["dt"].dt.normalize()
    b["hm"] = b["dt"].dt.hour * 100 + b["dt"].dt.minute
    b = b[b["date"] <= END]
    s = b[b["hm"] == sig_hm].set_index("date")["close"].rename("p_sig")
    e = b[b["hm"] == ent_hm].set_index("date")[ent_field].rename("p_ent")
    o = b[b["hm"] == first_hm].set_index("date")["open"].rename("o_bar")
    t = pd.concat([s, e, o], axis=1).join(dly, how="inner").dropna()
    t = t[t.index <= END]
    t["mis"] = (t["o_bar"] / t["open"] - 1).abs() > MISMATCH
    t = t[~t["mis"]]
    t["r_am"] = t["p_sig"] / t["pc"] - 1
    return t


def trades(t, cond, slip):
    x = t[cond].copy()
    x = x[x["p_ent"] < x["pc"] * LIMIT_UP]
    x["gross"] = x["close"] / x["p_ent"] - 1
    x["net"] = net_ret(x["p_ent"].to_numpy(), x["close"].to_numpy(), slip)
    return x


def boot(net, n=NBOOT, seed=0):
    """일자 부트스트랩(한 날 = 한 거래, V2도 날마다 1건)."""
    v = np.asarray(net, float)
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5), (m <= 0).mean()


def sim(x, code_col=None, init=INIT, slip=SLIP_BASE):
    """10만원 순차: 정수 주, 매 거래 전액, 수수료 원 단위 반영. 주를 못 사면 건너뜀."""
    cash, eq, n, skip = float(init), [], 0, 0
    for _, r in x.iterrows():
        ent = r["p_ent"] + slip * float(etf_tick(r["p_ent"]))
        q = int(cash // (ent * (1 + FEE)))
        if q == 0:
            skip += 1
            eq.append(cash)
            continue
        cash += q * (r["close"] * (1 - FEE - TAX_ETF) - ent * (1 + FEE))
        n += 1
        eq.append(cash)
    eq = np.array(eq) if eq else np.array([init])
    peak = np.maximum.accumulate(np.r_[init, eq])
    mdd = ((np.r_[init, eq] - peak) / peak).min()
    return cash, n, skip, mdd


def summarize(name, layer, x, rows, extra=None):
    if len(x) == 0:
        rows.append(dict(name=name, layer=layer, n=0))
        return
    lo, hi, p0 = boot(x["net"])
    half = len(x) // 2
    d = dict(name=name, layer=layer, n=len(x), days=x.index.nunique(), start=str(x.index.min().date()),
             end=str(x.index.max().date()), hit=(x["net"] > 0).mean(), gross=x["gross"].mean(),
             net=x["net"].mean(), ci_lo=lo, ci_hi=hi, p_le0=p0,
             t=x["net"].mean() / (x["net"].std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan,
             first=x["net"].iloc[:half].mean(), second=x["net"].iloc[half:].mean())
    if extra:
        d.update(extra)
    rows.append(d)


# ── 합성 데이터 검증 ────────────────────────────────────────────────────────
def selftest():
    # 3일. 전일 종가 1일차 기준 = 전날 행.
    days = pd.to_datetime(["2030-01-01", "2030-01-02", "2030-01-03", "2030-01-04"])
    dly = pd.DataFrame({"open": [40000, 40000, 40000, 40000], "close": [40000, 40000, 40100, 39900]}, index=days)
    dly.index.name = "date"
    dly["pc"] = dly["close"].shift(1)
    rows = []
    for d, (sig, ent) in zip(days, [(40000, 40000), (40100, 40000), (39900, 40000), (40200, 40000)]):
        for h in range(9, 15):
            o = dly.loc[d, "open"] if h == 9 else ent
            c = sig if h == 9 else ent
            rows.append(dict(dt=d + pd.Timedelta(hours=h), open=o, close=c))
    bars = pd.DataFrame(rows)
    global END   # 합성 날짜(2030년)가 END 필터에 걸리지 않도록 잠시 늘린다
    old, END = END, pd.Timestamp("2031-01-01")
    t = day_table(bars, dly, 900, 1400, "close", 900)
    END = old
    assert list(t.index) == list(days[1:]), t.index              # 첫날은 전일 종가 없음
    assert np.isclose(t.loc["2030-01-02", "r_am"], 40100 / 40000 - 1)  # 전일 종가 40000
    assert np.isclose(t.loc["2030-01-03", "r_am"], 39900 / 40000 - 1)
    x = trades(t, t["r_am"] > THR, 0.5)
    assert list(x.index) == [pd.Timestamp("2030-01-02"), pd.Timestamp("2030-01-04")]  # 1/3 음수 → 매매 없음
    exp = 40000 * (1 - FEE) / ((40000 + 2.5) * (1 + FEE)) - 1   # 1/2: 15:00 40000 → 종가 40000
    assert np.isclose(x.loc["2030-01-02", "net"], exp), (x.loc["2030-01-02", "net"], exp)
    exp4 = 39900 * (1 - FEE) / (40002.5 * (1 + FEE)) - 1
    assert np.isclose(x.loc["2030-01-04", "net"], exp4)
    # 룩어헤드: 10:00 이후 봉(진입 전)을 바꿔도 신호는 그대로여야 한다
    b2 = bars.copy()
    b2.loc[b2["dt"].dt.hour.between(10, 13), "close"] *= 1.5
    old, END = END, pd.Timestamp("2031-01-01")
    t2 = day_table(b2, dly, 900, 1400, "close", 900)
    END = old
    assert (t2["r_am"] == t["r_am"]).all()
    # 호가단위
    assert etf_tick(1999)[()] == 1 and etf_tick(2000)[()] == 5
    # 시뮬: 10만원, 40002.5*(1+FEE)=40008.5 → 2주
    c, n, skip, _ = sim(x)
    q = 2
    c1 = INIT + q * (40000 * (1 - FEE) - 40002.5 * (1 + FEE))
    q2 = int(c1 // (40002.5 * (1 + FEE)))
    c2 = c1 + q2 * (39900 * (1 - FEE) - 40002.5 * (1 + FEE))
    assert np.isclose(c, c2) and n == 2, (c, c2)
    # 시가 불일치 제외
    d3 = dly.copy(); d3.loc["2030-01-03", "open"] = 41000
    old, END = END, pd.Timestamp("2031-01-01")
    t3 = day_table(bars, d3, 900, 1400, "close", 900)
    END = old
    assert pd.Timestamp("2030-01-03") not in t3.index
    print("selftest OK (8 checks)")


# ── 본 실행 ───────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    selftest()
    dly = {c: daily(c) for c in CODES}
    H = {c: yahoo(c, "60m", "730d") for c in CODES}
    M5 = {c: yahoo(c, "5m", "60d") for c in CODES}
    tH = {c: day_table(H[c], dly[c], 900, 1400, "close", 900) for c in CODES}
    tH14 = {c: day_table(H[c], dly[c], 900, 1400, "open", 900) for c in CODES}
    tM5 = {c: day_table(M5[c], dly[c], 955, 1455, "close", 900) for c in CODES}
    m1 = naver_1m("278530")
    tM1 = day_table(m1, dly["278530"], 959, 1500, "open", 900)
    # 1분봉 층 청산가 검증: 네이버 15:30 봉 = Yahoo 일봉 종가
    b = m1.copy(); b["date"] = b["dt"].dt.normalize()
    c1530 = b[b["dt"].dt.strftime("%H%M") == "1530"].set_index("date")["close"]
    chk = pd.concat([c1530, dly["278530"]["close"]], axis=1, join="inner").loc[:END]
    print("1분봉 15:30 봉 vs Yahoo 종가 일치:", int((chk.iloc[:, 0] == chk.iloc[:, 1]).sum()), "/", len(chk))

    rows, trade_out = [], []

    def run(name, layer, t, cond, code, slip=SLIP_BASE, keep=True):
        x = trades(t, cond, slip)
        x["code"] = code
        summarize(name, layer, x, rows, dict(code=code, slip=slip))
        if keep:
            trade_out.append(x.assign(name=name, layer=layer, slip=slip))
        return x

    # 설계/검증 분할(60분봉 공통 날짜 기준)
    dates = tH["278530"].index
    cut = dates[len(dates) // 2]
    print(f"60분봉 {len(dates)}일  {dates.min().date()} ~ {dates.max().date()}  검증 시작 {cut.date()}")

    tp = tH["278530"]
    P = run("P 주규칙 200TR r_am>0 15:00→종가", "H", tp, tp["r_am"] > THR, "278530")
    for s in (0.0, 1.0):
        run(f"P 슬리피지 {s}틱", "H", tp, tp["r_am"] > THR, "278530", slip=s, keep=False)
    run("P 설계 절반", "H-design", tp[tp.index < cut], tp[tp.index < cut]["r_am"] > THR, "278530", keep=False)
    run("P 검증 절반", "H-valid", tp[tp.index >= cut], tp[tp.index >= cut]["r_am"] > THR, "278530", keep=False)
    run("C0 대조군 매일 15:00→종가", "H", tp, tp["r_am"].notna(), "278530")
    run("C0' r_am<=0 날 (참고)", "H", tp, tp["r_am"] <= THR, "278530", keep=False)
    tk = tH["229200"]
    run("V1 코스닥150 r_am>0", "H", tk, tk["r_am"] > THR, "229200")
    # V2: 양방향 롱 온리 — 신호는 200TR의 r_am, 음이면 인버스 매수
    ti = tH["114800"].join(tp[["r_am"]].rename(columns={"r_am": "sig"}), how="inner")
    xi = trades(ti, ti["sig"] < -THR, SLIP_BASE); xi["code"] = "114800"
    v2 = pd.concat([P.assign(code="278530"), xi]).sort_index()
    summarize("V2 양방향(음이면 인버스 1배)", "H", v2, rows, dict(code="278530/114800", slip=SLIP_BASE))
    summarize("V2 인버스 다리만", "H", xi, rows, dict(code="114800", slip=SLIP_BASE))
    trade_out.append(v2.assign(name="V2", layer="H", slip=SLIP_BASE))
    t14 = tH14["278530"]
    run("V3 200TR r_am>0 14:00→종가", "H", t14, t14["r_am"] > THR, "278530")
    t69 = tH["069500"]
    run("R KODEX200 주규칙(견고성)", "H", t69, t69["r_am"] > THR, "069500")

    # 5분봉·1분봉 층
    t5 = tM5["278530"]
    P5 = run("P 주규칙 (5분봉 59일)", "M5", t5, t5["r_am"] > THR, "278530")
    run("C0 대조군 (5분봉)", "M5", t5, t5["r_am"].notna(), "278530")
    t5k = tM5["229200"]
    run("V1 코스닥150 (5분봉)", "M5", t5k, t5k["r_am"] > THR, "229200")
    P1 = run("P 주규칙 (1분봉 6일)", "M1", tM1, tM1["r_am"] > THR, "278530")
    run("C0 대조군 (1분봉)", "M1", tM1, tM1["r_am"].notna(), "278530")

    # 60분봉 vs 5분봉 겹치는 날 가격 일치
    ov = pd.concat([tp["p_ent"], t5["p_ent"]], axis=1, join="inner")
    print("60분봉 14:00 종가 vs 5분봉 14:55 종가 일치:", int((ov.iloc[:, 0] == ov.iloc[:, 1]).sum()), "/", len(ov))
    ov2 = pd.concat([tp["r_am"], t5["r_am"]], axis=1, join="inner")
    print("신호 부호 일치(60분 vs 5분):", int((np.sign(ov2.iloc[:, 0]) == np.sign(ov2.iloc[:, 1])).sum()), "/", len(ov2))

    summ = pd.DataFrame(rows)
    # 시뮬레이션
    sims = []
    for name, x in [("P", P), ("C0", trades(tp, tp["r_am"].notna(), SLIP_BASE)), ("V1", trades(tk, tk["r_am"] > THR, SLIP_BASE)),
                    ("V2", v2), ("V3", trades(t14, t14["r_am"] > THR, SLIP_BASE)),
                    ("P-검증절반", P[P.index >= cut]), ("P-5분봉", P5), ("P-1분봉", P1)]:
        c, n, skip, mdd = sim(x)
        sims.append(dict(design=name, start=str(x.index.min().date()), end=str(x.index.max().date()),
                         trades=n, skipped=skip, final=round(c), ret=c / INIT - 1, mdd=mdd))
    sims = pd.DataFrame(sims)

    # 비용 분해: 필요 엣지
    tick_frac = (0.5 * etf_tick(P["p_ent"]) / P["p_ent"]).mean()
    cost = dict(fee_rt=2 * FEE, half_tick=tick_frac, total=2 * FEE + tick_frac,
                gross_P=P["gross"].mean(), gross_C0=trades(tp, tp["r_am"].notna(), 0)["gross"].mean(),
                gross_sd_P=P["gross"].std())
    # 수수료 민감도(사후 참고, 판정 아님): 일부 증권사 비대면 우대 수수료 0.0036% 가정
    ent = P["p_ent"].to_numpy() + SLIP_BASE * etf_tick(P["p_ent"])
    for f_ in (0.000036, 0.0):
        cost[f"net_P_fee{f_*100:.4f}pct"] = float((P["close"].to_numpy() * (1 - f_) / (ent * (1 + f_)) - 1).mean())
    # 연도별
    yr = P.groupby(P.index.year)["net"].agg(["size", "mean", lambda s: (s > 0).mean()])
    yr.columns = ["n", "net", "hit"]
    # 신호 강도 구간(진단, 판정 아님)
    tq = tp.dropna().copy()
    tq["late"] = tq["close"] / tq["p_ent"] - 1
    tq["bin"] = pd.qcut(tq["r_am"], 5)
    qb = tq.groupby("bin", observed=True)["late"].agg(["size", "mean"])
    rho = tq[["r_am", "late"]].corr().iloc[0, 1]

    summ.to_csv(os.path.join(OUT, "summary.csv"), index=False, encoding="utf-8-sig")
    sims.to_csv(os.path.join(OUT, "sim100k.csv"), index=False, encoding="utf-8-sig")
    pd.concat(trade_out).reset_index().to_csv(os.path.join(OUT, "trades.csv"), index=False, encoding="utf-8-sig")
    yr.to_csv(os.path.join(OUT, "by_year.csv"), encoding="utf-8-sig")
    qb.to_csv(os.path.join(OUT, "signal_bins.csv"), encoding="utf-8-sig")
    json.dump({k: float(v) for k, v in cost.items()} | {"rho_ram_late": float(rho), "cut": str(cut.date())},
              open(os.path.join(OUT, "cost.json"), "w"), indent=1)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    fmt = summ.copy()
    for c in ("hit", "gross", "net", "ci_lo", "ci_hi", "first", "second"):
        fmt[c] = (fmt[c] * 100).round(3)
    print(fmt[["name", "layer", "n", "start", "end", "hit", "gross", "net", "ci_lo", "ci_hi", "p_le0", "t", "first", "second"]].to_string())
    print(sims.to_string())
    print("비용", cost, "rho", rho)
    print(yr); print(qb)
    print(f"완료 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
