# -*- coding: utf-8 -*-
"""Arena 2 후보 4 — 단일가끼리 매매: '미국 급락 다음날' 시가 단일가 매수 → 당일 종가 단일가 매도

맡은 방향: 보완점 1(비용)·7(체결)·8(표본).
  시가(09:00 단일가)와 종가(15:30 단일가)는 둘 다 스프레드 0이다. 거래세 없는 1배 지수 ETF를
  시가 단일가에 사서 종가 단일가에 팔면 비용은 수수료 0.015%×2 = 0.03%뿐이다.
  진입·청산이 모두 일봉 가격이라 Yahoo 일봉으로 19년(2007~2026) 검정할 수 있다.
  무조건 버전(매일 시가→종가)은 이미 음수(-0.05%/일, Arena 1 §3.4)이므로
  '시가 단일가 전에 아는' 조건이 필요하다.

가설 (결과를 보기 전에 고정):
  한국 지수 시가는 전날 밤 미국장 움직임을 과잉 반영한다. 미국이 크게 빠진 다음날 한국 시가는
  과도하게 낮게 형성되고, 장중(시가→종가)에 일부 되돌린다 → 그날만 시가에 사서 종가에 판다.
  조건 변수는 미국 수익률이지 한국 시가가 아니다 — ProjectUS에서 확인한 '시가 공유 측정오차'
  (야간=O/C₋₁, 장중=C/O가 같은 O를 나눠 가짐)가 생기지 않는다.

신호의 정보 시점:
  us_ret(D) = SPX 종가(D보다 앞선 마지막 미국 거래일) / SPX 종가(직전 한국 거래일 Dp보다 앞선 마지막 미국 거래일) - 1
  = '직전 한국 장 마감 이후 끝난 미국 세션들의 누적 수익'. 미국 날짜 d의 세션은 한국 시각 d+1일 05~06시에 끝나므로
  d < D인 세션만 D의 09:00 전에 안다. 미국 날짜 = D인 세션(한국 장 마감 이후)은 절대 쓰지 않는다.
  한국 쪽 조건(V4)은 전일 종가/전전일 종가 - 1 (D 개장 전 확정).

고정 파라미터 (사전 등록 — 아래는 결과를 보기 전에 썼고 이후 바꾸지 않는다)
  상품 KOSPI200 : 278530 KODEX 200TR (상장 2017-11-21 이후), 그 전은 069500 KODEX 200 (Yahoo 2007-01~).
                  두 상품의 장중(시가→종가) 수익은 같은 지수라 동일해야 한다 — 겹치는 기간 상관으로 확인.
                  069500은 현재 10만원 초과라 10만원 계좌는 278530을 쓴다(상장 후 전환 규칙 고정).
  P  주 설계 : KOSPI200 ETF, us_ret ≤ -1.0% 인 날 시가 단일가 매수 → 종가 단일가 매도
  V1         : KOSPI200 ETF, us_ret ≤ -2.0% (더 강한 조건)
  V2         : 229200 KODEX 코스닥150 (2016-09~), us_ret ≤ -1.0%
  V3         : KOSPI200 ETF, us_ret ≥ +1.0% (반대쪽 과잉반응 — 롱 온리라 음수 예상, 대칭성 확인용)
  V4         : KOSPI200 ETF, 한국 전일 수익 ≤ -1.5% (미국 없이 국내 일간 되돌림)
  C0 대조군  : KOSPI200 ETF, 매일 (조건 없음) — 판정 대상 아님, 기준선
  α = 0.05 / 5 (P·V1~V4 본페로니). 판정은 P 하나.
  판정(P): 회당 순수익 > 0 AND 일자 부트스트랩 P(≤0) < α AND 전반·후반(거래일 중앙값 기준 시간순) 모두 양수
           AND 10만원 정수 주 시뮬 최종 > 10만원.
  설계/검증: 파라미터를 튜닝하지 않았다(임계값 -1%는 '하루 1% 하락'이라는 관습적 크기로 결과 전 고정).
           그래도 시간순 앞 절반(설계 구간)/뒤 절반(검증 구간)을 따로 보고, 뒤 절반 부호를 필수 조건에 넣는다.
비용: 수수료 매수·매도 각 0.015%, 증권거래세 0(ETF), 스프레드 0(시가·종가 모두 단일가).
      민감도: 체결가가 단일가보다 0.5틱 불리한 경우(시장가 주문이 단일가에 못 들어가 연속매매로 밀릴 때)도 표시.
      시가가 전일 종가 × 1.295 이상(상한가)이면 매수 불가로 제외.
데이터 정합: 일봉 시가 = 시가 단일가, 일봉 종가 = 종가 단일가인지 네이버 1분봉(09:00봉 시가, 15:30봉)과 최근 거래일 대조.
            거래량 0·시가 결측 일은 제외.
출력: results/arena2/cand_4/*.csv, 데이터 results/arena2/cand_4/data/
"""
import os, sys, time
import numpy as np, pandas as pd, requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
OUT = os.path.join(ROOT, "results", "arena2", "cand_4")
DATA = os.path.join(OUT, "data")
ARENA1 = os.path.join(ROOT, "results", "arena", "final", "data")   # 읽기 전용(1분봉 대조)
os.makedirs(DATA, exist_ok=True)

FEE = 0.00015
TAX_ETF = 0.0
LIMIT_UP = 1.295
INIT = 100_000
END = pd.Timestamp("2026-09-30")          # 20시 이후 수집 → 당일 종가 확정
N_VAR = 5
ALPHA = 0.05 / N_VAR
NBOOT = 10000
GAP_DAYS = 10
H = {"User-Agent": "Mozilla/5.0"}

# (이름, 상품키, 조건종류, 임계값)
VARIANTS = [
    ("P  KOSPI200 미국≤-1%", "K200", "us_le", -0.01),
    ("V1 KOSPI200 미국≤-2%", "K200", "us_le", -0.02),
    ("V2 코스닥150 미국≤-1%", "KQ150", "us_le", -0.01),
    ("V3 KOSPI200 미국≥+1%", "K200", "us_ge", +0.01),
    ("V4 KOSPI200 한국전일≤-1.5%", "K200", "kr_le", -0.015),
    ("C0 대조군 KOSPI200 매일", "K200", "all", 0.0),
]


def tick(p):
    return 1.0 if p < 2000 else 5.0


# ── 데이터 ─────────────────────────────────────────────────────────────

def get(url, params):
    for i in range(5):
        try:
            r = requests.get(url, params=params, headers=H, timeout=30)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(2 + 2 * i)
    raise RuntimeError(url)


def yahoo_daily(sym):
    fn = sym.replace("^", "IDX_").replace(".", "_")
    p = os.path.join(DATA, f"{fn}_1d.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    j = get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}", {"period1": 0, "period2": int(time.time()), "interval": "1d"})   # range=max는 월봉으로 온다
    r = j["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    tz = r["meta"].get("exchangeTimezoneName", "UTC")
    dt = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(tz).tz_localize(None)
    f = pd.DataFrame({"dt": dt, "open": q["open"], "high": q["high"], "low": q["low"],
                      "close": q["close"], "volume": q["volume"]})
    f.to_parquet(p, index=False)
    return f


def naver_1m(code):
    p = os.path.join(DATA, f"{code}_1m.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    a = os.path.join(ARENA1, f"{code}_1m.parquet")
    if os.path.exists(a):
        f = pd.read_parquet(a)
    else:
        j = get(f"https://api.stock.naver.com/chart/domestic/item/{code}/minute",
                {"startDateTime": "202609010900", "endDateTime": "202609302000"})
        f = pd.DataFrame(j).rename(columns={"localDateTime": "dt", "openPrice": "open", "highPrice": "high",
                                            "lowPrice": "low", "currentPrice": "close"})
        f["dt"] = pd.to_datetime(f["dt"], format="%Y%m%d%H%M%S")
        f = f[["dt", "open", "high", "low", "close"]]
    f.to_parquet(p, index=False)
    return f


def naver_daily(code):
    """네이버 siseJson 일봉(배당 수정주가 — 수준은 다르나 같은 날 시가/종가 비율은 KRX 원가격과 같아야 한다)."""
    import ast
    p = os.path.join(DATA, f"{code}_naver_1d.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    r = requests.get("https://api.finance.naver.com/siseJson.naver", headers=H, timeout=60,
                     params={"symbol": code, "requestType": 1, "startTime": "20020101", "endTime": "20260930", "timeframe": "day"})
    rows = ast.literal_eval(r.text.strip())
    f = pd.DataFrame(rows[1:], columns=["date", "open", "high", "low", "close", "volume", "frgn"])
    f["date"] = pd.to_datetime(f["date"])
    f.to_parquet(p, index=False)
    return f


def kr_daily(raw):
    d = raw.copy()
    d["date"] = d["dt"].dt.normalize()
    d = d.dropna(subset=["open", "close"])
    d = d[(d["open"] > 0) & (d["close"] > 0) & (d["volume"].fillna(0) > 0) & (d["date"] <= END)]
    d = d.drop_duplicates("date", keep="last").sort_values("date").set_index("date")
    d["prev_close"] = d["close"].shift(1)
    d["prev2_close"] = d["close"].shift(2)
    d["prev_date"] = pd.Series(d.index, index=d.index).shift(1)
    # 데이터 구멍(Yahoo 069500은 2007-02~2009-03 결측): 직전 행이 10일 넘게 떨어져 있으면 '전일' 정보를 쓰지 않는다
    gap = (pd.Series(d.index, index=d.index) - d["prev_date"]).dt.days
    d.loc[gap > GAP_DAYS, ["prev_close", "prev2_close", "prev_date"]] = np.nan
    gap2 = gap.shift(1)
    d.loc[gap2 > GAP_DAYS, "prev2_close"] = np.nan
    return d[["open", "high", "low", "close", "prev_close", "prev2_close", "prev_date"]]


def us_close_series(raw):
    u = raw.dropna(subset=["close"]).copy()
    u["udate"] = u["dt"].dt.normalize()        # 거래소 현지(뉴욕) 날짜
    return u.drop_duplicates("udate", keep="last").set_index("udate")["close"].sort_index()


def us_signal(kr_dates, prev_dates, usc):
    """D의 09:00(KST) 전에 끝난 미국 세션 = 미국 날짜 < D. 직전 한국 거래일 Dp 이후 새로 끝난 세션들의 누적 수익.
    Dp 장 마감(15:30 KST) 뒤 끝난 세션 = 미국 날짜 ≥ Dp 인 세션. 따라서 us(D) = C[last < D] / C[last < Dp] - 1."""
    idx = usc.index.values
    c = usc.values
    def last_before(ts):
        k = np.searchsorted(idx, np.datetime64(ts), side="left") - 1
        return c[k] if k >= 0 else np.nan
    out = []
    for D, Dp in zip(kr_dates, prev_dates):
        if pd.isna(Dp):
            out.append(np.nan)
            continue
        out.append(last_before(D) / last_before(Dp) - 1)
    return np.array(out)


def day_frame(kr, usc):
    x = kr.copy()
    x["us"] = us_signal(x.index, x["prev_date"], usc)
    x["kr_prev"] = x["prev_close"] / x["prev2_close"] - 1
    x["gross"] = x["close"] / x["open"] - 1
    x = x[x["open"] < x["prev_close"] * LIMIT_UP]                # 상한가 시가 → 매수 불가
    return x.dropna(subset=["us", "gross", "prev_close"])


def select(x, kind, thr):
    if kind == "us_le":
        return x[x["us"] <= thr]
    if kind == "us_ge":
        return x[x["us"] >= thr]
    if kind == "kr_le":
        return x[x["kr_prev"].notna() & (x["kr_prev"] <= thr)]
    return x


def add_net(x, fee=FEE, slip_ticks=0.0):
    x = x.copy()
    x["ent"] = x["open"] + slip_ticks * x["open"].map(tick)
    x["ext"] = x["close"] - slip_ticks * x["close"].map(tick)
    x["net"] = x["ext"] * (1 - fee - TAX_ETF) / (x["ent"] * (1 + fee)) - 1
    return x


# ── 통계 ──────────────────────────────────────────────────────────────

def boot(net, dates, n=NBOOT, seed=0):
    s = pd.DataFrame({"d": dates, "x": net}).groupby("d")["x"].agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(s), (n, len(s)))
    bs = s["sum"].to_numpy()[k].sum(1) / s["size"].to_numpy()[k].sum(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5), (bs <= 0).mean()


def sim(x, init=INIT, fee=FEE):
    """10만원, 정수 주, 하루 1회, 매번 전액. 살 수 없으면(1주 > 현금) 건너뜀."""
    cash, n, used, peak, mdd = float(init), 0, [], float(init), 0.0
    for _, r in x.sort_index().iterrows():
        q = int(cash // (r["ent"] * (1 + fee)))
        if q < 1:
            continue
        cost = q * r["ent"] * (1 + fee)
        used.append(cost / cash)
        cash += q * r["ext"] * (1 - fee - TAX_ETF) - cost
        n += 1
        peak = max(peak, cash)
        mdd = min(mdd, cash / peak - 1)
    return round(cash), n, (np.mean(used) if used else np.nan), mdd


def summarize(name, x, fee=FEE, slip=0.0, alpha=ALPHA):
    x = add_net(x, fee, slip)
    row = {"variant": name, "fee": fee, "slip_ticks": slip, "n": len(x)}
    if len(x) < 3:
        return row
    net = x["net"].to_numpy()
    dates = x.index.values
    lo, hi, p0 = boot(net, dates)
    cut = np.sort(dates)[len(dates) // 2]
    fin, nt, used, mdd = sim(x, fee=fee)
    row.update({
        "days": len(np.unique(dates)), "first": str(pd.Timestamp(dates.min()).date()),
        "last": str(pd.Timestamp(dates.max()).date()), "win_rate": (net > 0).mean(),
        "gross_mean_%": x["gross"].mean() * 100, "net_mean_%": net.mean() * 100, "net_median_%": np.median(net) * 100,
        "net_sd_%": net.std() * 100, "ci_lo_%": lo * 100, "ci_hi_%": hi * 100, "p_le0": p0,
        "t_stat": net.mean() / (net.std(ddof=1) / np.sqrt(len(net))),
        "h1_n": int((dates < cut).sum()), "h1_%": net[dates < cut].mean() * 100,
        "h2_n": int((dates >= cut).sum()), "h2_%": net[dates >= cut].mean() * 100,
        "h_cut": str(pd.Timestamp(cut).date()),
        "sim_final": fin, "sim_trades": nt, "sim_invested": used, "sim_mdd_%": mdd * 100,
    })
    row["pass"] = bool(row["net_mean_%"] > 0 and p0 < alpha and row["h1_%"] > 0 and row["h2_%"] > 0 and fin > INIT)
    return row


# ── 합성 검증 ─────────────────────────────────────────────────────────

def synth(n_days=2000, eff=0.003, seed=7):
    rng = np.random.default_rng(seed)
    kd = pd.bdate_range("2010-01-04", periods=n_days)
    ud = pd.bdate_range("2009-12-31", kd[-1])               # 미국 평일 세션(현지 날짜). 날짜 d 세션은 한국 d+1 새벽에 끝남
    usr = rng.normal(0, 0.012, len(ud))
    usc = pd.Series(4000 * np.cumprod(1 + usr), index=ud)
    pc = 20000.0
    rows = []
    for D in kd:
        o = float(round(pc * (1 + rng.normal(0, 0.005))))
        rows.append({"dt": D, "open": o, "high": o, "low": o, "close": o, "volume": 1.0})
        pc = o
    kr = kr_daily(pd.DataFrame(rows))
    x = day_frame(kr, usc)
    rng2 = np.random.default_rng(seed + 1)
    g = np.where(x["us"] <= -0.01, eff, 0.0) + rng2.normal(0, 0.002, len(x))
    x["close"] = x["open"] * (1 + g)
    x["gross"] = x["close"] / x["open"] - 1
    return kr, usc, x


def selftest():
    res = []
    # 1) 비용식: 시가=종가면 순손익 = (1-f)/(1+f)-1
    t = pd.DataFrame({"open": [40000.0], "close": [40000.0], "gross": [0.0]}, index=[pd.Timestamp("2020-01-02")])
    v = add_net(t)["net"].iloc[0]
    res.append(("비용식 시가=종가 → -0.02999%", abs(v - ((1 - FEE) / (1 + FEE) - 1)) < 1e-12))
    # 2) 심은 효과 복원: us≤-1%인 날 +0.3%
    kr, usc, x = synth()
    s = select(x, "us_le", -0.01)
    r = summarize("synth", s)
    res.append((f"심은 +0.30% 복원: 순 {r['net_mean_%']:+.3f}% (기대 ≈ +0.27%)", abs(r["net_mean_%"] - 0.27) < 0.05))
    c = select(x, "all", 0)
    r0 = summarize("synth_all", c)
    res.append((f"무조건 희석: 순 {r0['net_mean_%']:+.3f}% < 조건부", r0["net_mean_%"] < r["net_mean_%"]))
    # 3) 무효과 합성: 조건부 = 비용만큼 음수, 구간이 0을 덮거나 음수
    rng = np.random.default_rng(3)
    xn = x.copy()
    xn["close"] = xn["open"] * (1 + rng.normal(0, 0.002, len(xn)))
    xn["gross"] = xn["close"] / xn["open"] - 1
    rn = summarize("null", select(xn, "us_le", -0.01))
    res.append((f"무효과 합성: 순 {rn['net_mean_%']:+.3f}%, 통과 {rn['pass']}", not rn["pass"]))
    # 4) 룩어헤드 교란: D 당일·이후 미국 종가, D 당일 이후 한국 가격을 바꿔도 us(D), kr_prev(D) 불변
    D = kr.index[1000]
    base = day_frame(kr, usc).loc[D, ["us", "kr_prev"]]
    usc2 = usc.copy()
    usc2[usc2.index >= D] *= 1.5 + np.arange((usc2.index >= D).sum()) * 0.01
    kr2 = kr.copy()
    kr2.loc[kr2.index >= D, ["open", "close"]] *= 0.7
    kr2 = kr_daily(kr2.reset_index().rename(columns={"date": "dt"}).assign(volume=1.0, high=0, low=0))
    pert = day_frame(kr2, usc2).loc[D, ["us", "kr_prev"]]
    res.append(("룩어헤드 교란(미국 날짜≥D, 한국 ≥D 가격 변경) → 신호 불변", np.allclose(base.values.astype(float), pert.values.astype(float))))
    # 반대로 D 이전 미국 세션을 바꾸면 신호가 바뀌어야 한다(검사가 헛돌지 않음)
    usc3 = usc.copy()
    k = usc3.index[usc3.index < D][-1]
    usc3[k] *= 1.1
    ch = day_frame(kr, usc3).loc[D, "us"]
    res.append(("D 직전 미국 세션 변경 → 신호 변화(검사 민감도)", not np.isclose(ch, base["us"])))
    # 5) 달력: 월요일 신호 = 금요일 미국 세션 1개(목요일 세션은 금요일 한국 신호에 이미 사용)
    kd = pd.DatetimeIndex(["2020-01-09", "2020-01-10", "2020-01-13"])  # 목·금·월
    ud = pd.DatetimeIndex(["2020-01-08", "2020-01-09", "2020-01-10", "2020-01-13"])
    uc = pd.Series([100.0, 101.0, 99.99, 150.0], index=ud)
    sg = us_signal(kd[1:], kd[:-1], uc)
    res.append((f"달력: 금 신호 {sg[0]*100:+.2f}% (목 세션 +1%), 월 신호 {sg[1]*100:+.2f}% (금 세션 -1%)",
                np.allclose(sg, [0.01, 99.99 / 101 - 1])))
    # 6) 미국 휴장: 한국 D 직전에 새 미국 세션이 없으면 us = 0
    kd = pd.DatetimeIndex(["2020-07-03", "2020-07-06"])
    uc = pd.Series([100.0, 105.0], index=pd.DatetimeIndex(["2020-07-01", "2020-07-02"]))
    sg = us_signal(kd[1:], kd[:-1], uc)
    res.append(("미국 휴장 사이: 새 세션 없으면 신호 0", np.allclose(sg, [0.0])))
    # 7) 정수 주: 1주가 현금보다 비싸면 매매 없음
    t = pd.DataFrame({"open": [150000.0], "close": [160000.0], "gross": [0.0]}, index=[pd.Timestamp("2020-01-02")])
    fin, nt, _, _ = sim(add_net(t))
    res.append(("정수 주: 15만원짜리는 10만원으로 못 산다", nt == 0 and fin == INIT))
    # 8) 상한가 시가 제외
    kk = pd.DataFrame({"dt": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]), "open": [100, 100, 130.0],
                       "high": 0, "low": 0, "close": [100, 100, 130.0], "volume": 1.0})
    xx = day_frame(kr_daily(kk), pd.Series([1.0, 1.0, 1.0], index=pd.to_datetime(["2019-12-31", "2020-01-02", "2020-01-03"])))
    res.append(("상한가 시가(+30%) 매수 불가 제외", pd.Timestamp("2020-01-06") not in xx.index))
    ok = all(r[1] for r in res)
    for name, r in res:
        print(("  PASS " if r else "  FAIL ") + name)
    return ok, res


# ── 본 실행 ───────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    print("[selftest]")
    ok, st = selftest()
    pd.DataFrame(st, columns=["check", "pass"]).to_csv(os.path.join(OUT, "selftest.csv"), index=False, encoding="utf-8-sig")
    if not ok:
        sys.exit("selftest 실패")

    raw = {s: yahoo_daily(s) for s in ["069500.KS", "278530.KS", "229200.KS", "^GSPC"]}
    usc = us_close_series(raw["^GSPC"])
    k069 = kr_daily(raw["069500.KS"])
    k278 = kr_daily(raw["278530.KS"])
    k229 = kr_daily(raw["229200.KS"])

    # 데이터 품질: 시가==전일종가 비율(과거 Yahoo 결함 탐지), 시가==고==저==종 비율
    q = []
    for nm, k in (("069500", k069), ("278530", k278), ("229200", k229)):
        kk = k.copy()
        kk["yr"] = kk.index.year
        for y, g in kk.groupby("yr"):
            q.append({"code": nm, "year": y, "days": len(g), "open_eq_prevclose_%": (g["open"] == g["prev_close"]).mean() * 100,
                      "flat_%": ((g["open"] == g["high"]) & (g["high"] == g["low"]) & (g["low"] == g["close"])).mean() * 100,
                      "gross_mean_%": (g["close"] / g["open"] - 1).mean() * 100})
    pd.DataFrame(q).to_csv(os.path.join(OUT, "data_quality_by_year.csv"), index=False, encoding="utf-8-sig")

    # Yahoo ↔ 네이버: 같은 날 장중 수익(종가/시가) 일치 — 두 출처가 같은 시가·종가를 기록했는가
    src = []
    for code, k in (("069500", k069), ("278530", k278), ("229200", k229)):
        try:
            n = naver_daily(code).set_index("date")
        except Exception as e:
            print("  네이버 일봉 실패", code, e)
            continue
        j = n[n.index <= pd.Timestamp("2026-09-11")].join(k, rsuffix="_y", how="inner")   # 09-14부터 네이버 종가=NXT
        dd = (j["close"] / j["open"] - j["close_y"] / j["open_y"]).abs()
        src.append({"code": code, "days": len(j), "first": str(j.index.min().date()),
                    "intraday_ret_diff_gt_0.05%p": int((dd > 0.0005).sum()), "max_diff_%p": dd.max() * 100})
    src = pd.DataFrame(src)
    src.to_csv(os.path.join(OUT, "source_check_naver.csv"), index=False, encoding="utf-8-sig")
    print("[Yahoo vs 네이버 장중 수익 일치]")
    print(src.to_string(index=False))

    # 069500 ↔ 278530 겹치는 기간 장중 수익 일치
    ov = pd.DataFrame({"a": k069["close"] / k069["open"] - 1, "b": k278["close"] / k278["open"] - 1}).dropna()
    ov_corr, ov_mad = ov.corr().iloc[0, 1], (ov["a"] - ov["b"]).abs().mean() * 100
    print(f"[069500 vs 278530 장중 수익] 겹침 {len(ov)}일 상관 {ov_corr:.4f}, 평균 절대차 {ov_mad:.4f}%p, "
          f"평균 {ov['a'].mean()*100:+.4f}% vs {ov['b'].mean()*100:+.4f}%")
    # 같은 지수 ETF인데 시가가 다르다 = 얇은 ETF의 시가 단일가가 기초자산과 어긋난다(LP 호가 공백 추정)
    g69 = k069["open"] / k069["prev_close"] - 1
    g278 = k278["open"] / k278["prev_close"] - 1
    gg = pd.DataFrame({"g069": g69, "g278": g278}).dropna()
    stale = ((gg["g278"] == 0) & (gg["g069"].abs() > 0.005))
    ovd = pd.DataFrame([{"overlap_days": len(ov), "corr_intraday": ov_corr, "mean_abs_diff_%p": ov_mad,
                         "days_absdiff_gt_0.5%p": int(((ov["a"] - ov["b"]).abs() > 0.005).sum()),
                         "mean_069500_%": ov["a"].mean() * 100, "mean_278530_%": ov["b"].mean() * 100,
                         "days_278530_open_eq_prevclose_while_069500_gap_gt_0.5%": int(stale.sum())}])
    ovd.to_csv(os.path.join(OUT, "etf_open_consistency.csv"), index=False, encoding="utf-8-sig")
    print(ovd.round(4).to_string(index=False))

    # 시가·종가 = 단일가 확인 (네이버 1분봉 09:00봉 시가, 15:30봉)
    chk = []
    for code, k in (("278530", k278), ("229200", k229), ("069500", k069)):
        try:
            m = naver_1m(code)
        except Exception as e:
            print("  1분봉 실패", code, e)
            continue
        m["date"] = m["dt"].dt.normalize()
        m["hm"] = m["dt"].dt.hour * 100 + m["dt"].dt.minute
        for d, g in m.groupby("date"):
            if d not in k.index:
                continue
            o = g[g["hm"] == 900]
            c = g[g["hm"] == 1530]
            chk.append({"code": code, "date": str(d.date()), "yahoo_open": k.loc[d, "open"],
                        "naver_0900_open": o["open"].iloc[0] if len(o) else np.nan,
                        "yahoo_close": k.loc[d, "close"], "naver_1530": c["close"].iloc[0] if len(c) else np.nan})
    chk = pd.DataFrame(chk)
    chk["open_match"] = chk["yahoo_open"] == chk["naver_0900_open"]
    chk["close_match"] = chk["yahoo_close"] == chk["naver_1530"]
    chk.to_csv(os.path.join(OUT, "auction_price_check.csv"), index=False, encoding="utf-8-sig")
    print(f"[단일가 대조] {len(chk)}일·종목: 시가 일치 {chk['open_match'].sum()}/{len(chk)}, "
          f"종가 일치 {chk['close_match'].sum()}/{len(chk)}")

    # 상품 프레임: KOSPI200 = 278530 상장 전 069500, 이후 278530
    sw = k278.index.min()
    f069 = day_frame(k069, usc)
    f278 = day_frame(k278, usc)
    fK = pd.concat([f069[f069.index < sw].assign(code="069500"), f278.assign(code="278530")])
    fQ = day_frame(k229, usc).assign(code="229200")
    frames = {"K200": fK, "KQ150": fQ}
    print(f"[표본] KOSPI200 {fK.index.min().date()}~{fK.index.max().date()} {len(fK)}일 (전환 {sw.date()}), "
          f"코스닥150 {fQ.index.min().date()}~ {len(fQ)}일")

    rows, trades = [], []
    for name, inst, kind, thr in VARIANTS:
        s = select(frames[inst], kind, thr)
        r = summarize(name, s, alpha=ALPHA if not name.startswith("C0") else 1.0)
        rows.append(r)
        tt = add_net(s)
        tt["variant"] = name
        trades.append(tt)
    summ = pd.DataFrame(rows)
    summ["pass"] = summ["pass"].astype(object)
    summ.loc[summ["variant"].str.startswith("C0"), "pass"] = "기준선"
    summ.to_csv(os.path.join(OUT, "summary.csv"), index=False, encoding="utf-8-sig")
    tr = pd.concat(trades)
    tr.index.name = "date"
    tr[["variant", "code", "us", "kr_prev", "open", "close", "gross", "net"]].to_csv(
        os.path.join(OUT, "trades.csv"), encoding="utf-8-sig")

    # 민감도: 슬리피지 0.5틱(양쪽), 수수료 0.005%·0
    sens = []
    for name, inst, kind, thr in VARIANTS[:1] + VARIANTS[-1:]:
        s = select(frames[inst], kind, thr)
        for fee, slip in ((FEE, 0.0), (FEE, 0.5), (0.00005, 0.0), (0.0, 0.0)):
            sens.append(summarize(name, s, fee=fee, slip=slip))
    # 사후 견고성(판정 아님): 상품 하나로만, 2026년 제외
    sP = select(fK, "us_le", -0.01)
    sens.append(summarize("사후 P 069500만(2009~2026, 전 기간)", select(f069, "us_le", -0.01)))
    sens.append(summarize("사후 P 278530만(2017-11~)", select(f278, "us_le", -0.01)))
    sens.append(summarize("사후 P 2026년 제외", sP[sP.index.year < 2026]))
    sens.append(summarize("사후 P 고정 달력 앞(2009~2017)", sP[sP.index < pd.Timestamp("2018-01-01")]))
    sens.append(summarize("사후 P 고정 달력 뒤(2018~2026)", sP[sP.index >= pd.Timestamp("2018-01-01")]))
    pd.DataFrame(sens).to_csv(os.path.join(OUT, "sensitivity.csv"), index=False, encoding="utf-8-sig")

    # 연도별 (P, C0)
    by = []
    for name, inst, kind, thr in (VARIANTS[0], VARIANTS[-1]):
        s = add_net(select(frames[inst], kind, thr))
        for y, g in s.groupby(s.index.year):
            by.append({"variant": name, "year": y, "n": len(g), "net_mean_%": g["net"].mean() * 100,
                       "gross_mean_%": g["gross"].mean() * 100, "win_rate": (g["net"] > 0).mean()})
    by = pd.DataFrame(by)
    by.to_csv(os.path.join(OUT, "by_year.csv"), index=False, encoding="utf-8-sig")

    # 해석용(사후): 미국 수익 구간별 장중 비용 전 수익, 상관
    dec = []
    for inst, f in frames.items():
        bins = [-np.inf, -0.02, -0.01, -0.005, 0, 0.005, 0.01, 0.02, np.inf]
        g = f.groupby(pd.cut(f["us"], bins), observed=False)["gross"].agg(["size", "mean"])
        for iv, r in g.iterrows():
            dec.append({"inst": inst, "us_bin": str(iv), "n": r["size"], "gross_mean_%": r["mean"] * 100})
        dec.append({"inst": inst, "us_bin": "corr(us, gross)", "n": len(f), "gross_mean_%": f[["us", "gross"]].corr().iloc[0, 1]})
        # 갭(시가/전일종가)과의 관계: 미국이 갭을 얼마나 설명하는가 — 해석용
        gap = f["open"] / f["prev_close"] - 1
        dec.append({"inst": inst, "us_bin": "corr(us, gap)", "n": len(f), "gross_mean_%": np.corrcoef(f["us"], gap)[0, 1]})
    pd.DataFrame(dec).to_csv(os.path.join(OUT, "us_bins.csv"), index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["variant", "n", "first", "last", "win_rate", "gross_mean_%", "net_mean_%", "ci_lo_%", "ci_hi_%", "p_le0",
            "t_stat", "h1_%", "h2_%", "sim_final", "sim_trades", "sim_mdd_%", "pass"]
    print(summ[cols].round(4).to_string(index=False))
    print(pd.DataFrame(sens)[["variant", "fee", "slip_ticks", "n", "net_mean_%", "ci_lo_%", "ci_hi_%", "p_le0", "h1_%", "h2_%", "sim_final", "sim_mdd_%"]].round(4).to_string(index=False))
    print(pd.DataFrame(dec).round(4).to_string(index=False))
    print(by[by["variant"].str.startswith("P")].round(3).to_string(index=False))
    print(f"완료 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
