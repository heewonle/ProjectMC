# -*- coding: utf-8 -*-
"""Arena 후보 1 — 세금 없는 지수 ETF로 '장 막판 90분' 장중 모멘텀 스캘핑

설계 근거 (결과를 보기 전에 적음)
  - 개별주 스캘핑은 왕복 ≈0.35%(거래세 0.20% + 수수료 0.03% + 호가 0.12%)가 벽이다. 가장 좋은 신호의
    엣지(+0.17%p, 그것도 상대)가 그 절반이다. → 신호를 바꾸기 전에 **비용 구조**를 바꾼다.
  - 국내 주식형 ETF 매도에는 증권거래세가 없다. 수수료 0.03% + 호가 반 틱. 가격 ~4만원 ETF의 5원 틱은
    0.0125% → 왕복 ≈0.037%. 개별주 대비 약 1/10.
  - 10만원 제약: KODEX 200(≈11만원)은 1주도 못 산다. 레버리지 ETF(2x)는 기본예탁금 1,000만원 +
    사전교육 대상이라 10만원 계좌로는 매수 불가. → 1배 KOSPI200 ETF 중 10만원 미만인
    **KODEX 200TR(278530, ≈4만원, 일 거래대금 수백억)**.
  - 신호: 시장 장중 모멘텀(Gao·Han·Li·Zhou 2018, JFE): 첫 구간 수익률이 마지막 구간 수익률을 예측.
    롱 온리라 양(+)일 때만 산다. 한국 정규장 연속매매는 15:20에 끝나고 15:30 종가 단일가(스프레드 없음)로
    판다. Yahoo 60분봉(≈3년)과 5분봉(60일)에서 같은 규칙을 돌릴 수 있게 시각을 정했다.

고정 파라미터 (튜닝 없음. 아래 변형 5개가 본 것의 전부)
  P  주 설계 : 278530, 신호 = 전일 KRX 종가 → 10:00 가격(09시대 마지막 체결) 수익률 > 0
               → 14:00 시가 + 0.5틱(시장가) 매수 → 당일 15:30 종가 단일가 매도(스프레드 0). 손절·익절 없음.
  V1 대조군  : 278530, 조건 없이 매일 14:00 매수 → 종가 매도 (신호가 뭘 더하는지)
  V2 종목변경: 229200 KODEX 코스닥150 (≈1.4만원, 틱 0.035%), P와 같은 규칙
  V3 음(-)측 : 신호 < 0인 날 114800 KODEX 인버스(1배) 14:00 매수 → 종가 매도 (공매도 대신 인버스 매수)
  V4 짧은 창 : 278530, 신호 = 전일 종가 → 09:30, 진입 14:55 시가 → 종가 (5분봉·1분봉에서만 계산 가능)
  비용: 수수료 매수·매도 각 0.015%, 증권거래세 0 (ETF), 진입 호가 0.5틱(ETF 틱: 2,000원 미만 1원, 이상 5원),
        청산은 종가 단일가라 스프레드 0. 민감도: 진입 0 / 0.5 / 1 / 2틱.
  세금 가정: 국내 주식형 ETF(인버스 포함, 기초지수 KOSPI200) 매매차익 비과세. V3은 보수 민감도로
        이익 거래에 15.4% 배당소득세를 물린 값도 함께 적는다.
  상한가: 진입가 ≥ 전일 종가 × 1.295 이면 매수 불가.
  기준 불일치: Yahoo 일봉 시가와 분봉 첫 시가가 0.2% 넘게 다르면 그날 제외.

판정 기준 (미리 고정)
  주 데이터 = Yahoo 60분봉 ≈3년(주 설계 P). 통과 = 회당 순수익 > 0 AND 일자 부트스트랩 P(≤0) < 0.01
  (변형 5개 본페로니 0.05/5) AND 전반·후반 모두 양수 AND 10만원 순차 시뮬 > 100,000원.
  5분봉 60일은 앞 30일/뒤 29일로 나눠 부호 확인, 1분봉(네이버, 최근 ~7일)은 방향 확인.
출력: results/arena/cand_1/*.csv, 데이터 캐시 results/arena/cand_1/data/
"""
import os, sys, json, time
import numpy as np, pandas as pd, requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
OUT = os.path.join(ROOT, "results", "arena", "cand_1")
DATA = os.path.join(OUT, "data")
os.makedirs(DATA, exist_ok=True)

FEE = 0.00015
TAX_ETF = 0.0
SLIP_TICKS = 0.5
LIMIT_UP = 1.295
MISMATCH = 0.002
DIV_TAX = 0.154
ALPHA = 0.05 / 5
INIT = 100_000
CODES = {"278530": "KODEX 200TR", "229200": "KODEX 코스닥150", "114800": "KODEX 인버스"}
H = {"User-Agent": "Mozilla/5.0"}

# 변형 정의: (이름, 거래 종목, 신호 종목, 신호 시각 hm(그 봉 종가), 진입 시각 hm(그 봉 시가), 방향 +1/-1/0)
VARIANTS = [
    ("P  주설계 200TR 10시 신호→14:00", "278530", "278530", "10", "open1400", +1),
    ("V1 대조군 200TR 무조건 14:00", "278530", "278530", "10", "open1400", 0),
    ("V2 코스닥150 10시 신호→14:00", "229200", "229200", "10", "open1400", +1),
    ("V3 인버스 음(-)신호→14:00", "114800", "278530", "10", "open1400", -1),
    ("V4 200TR 09:30 신호→14:55", "278530", "278530", "0930", "open1455", +1),
]


def tick(p):
    return 1.0 if p < 2000 else 5.0


# ── 데이터 ────────────────────────────────────────────────────────────

def get(url, params):
    for i in range(4):
        try:
            r = requests.get(url, params=params, headers=H, timeout=30)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(1 + i)
    raise RuntimeError(url)


def yahoo(code, iv, rg):
    p = os.path.join(DATA, f"{code}_{iv}.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    r = get(f"https://query1.finance.yahoo.com/v8/finance/chart/{code}.KS", {"range": rg, "interval": iv})
    r = r["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    dt = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert("Asia/Seoul").tz_localize(None)
    f = pd.DataFrame({"dt": dt, "open": q["open"], "high": q["high"], "low": q["low"],
                      "close": q["close"], "volume": q["volume"]}).dropna(subset=["open", "close"])
    f.to_parquet(p, index=False)
    return f


def naver_1m(code):
    p = os.path.join(DATA, f"{code}_1m.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    j = get(f"https://api.stock.naver.com/chart/domestic/item/{code}/minute",
            {"startDateTime": "202609010900", "endDateTime": "202609302000"})
    f = pd.DataFrame(j).rename(columns={"localDateTime": "dt", "openPrice": "open", "highPrice": "high",
                                        "lowPrice": "low", "currentPrice": "close"})
    f["dt"] = pd.to_datetime(f["dt"], format="%Y%m%d%H%M%S")
    f = f[["dt", "open", "high", "low", "close"]]
    f.to_parquet(p, index=False)
    return f


def daily(code):
    d = yahoo(code, "1d", "10y").copy()
    d["date"] = d["dt"].dt.normalize()
    d = d.drop_duplicates("date", keep="last").sort_values("date").set_index("date")
    d["prev_close"] = d["close"].shift(1)
    return d[["open", "close", "prev_close"]]


# ── 봉 → 일별 스냅샷 ───────────────────────────────────────────────────

def snapshots(bars, bm):
    """bars: dt, open, close (정규장). 반환: 날짜별 {'first_open', 'px@hm'(그 시각 직전 체결), 'open@hm'}.
    px@HHMM = 시각 HH:MM 이전에 끝난 마지막 봉의 종가 (= 그 시각에 알 수 있는 가격).
    open@HHMM = HH:MM에 시작하는 봉의 시가 (= 그 시각의 시장가 체결 기준가)."""
    b = bars.copy()
    b["date"] = b["dt"].dt.normalize()
    b["hm"] = b["dt"].dt.hour * 100 + b["dt"].dt.minute
    b = b[(b["hm"] >= 900) & (b["hm"] < 1520)].sort_values("dt")
    b["end"] = b["dt"] + pd.Timedelta(minutes=bm)
    rows = []
    for d, g in b.groupby("date"):
        if g["hm"].iloc[0] != 900:          # 10시 개장일(연초·수능) 등은 제외
            continue
        r = {"date": d, "first_open": g["open"].iloc[0]}
        for key, t in (("px10", "10:00"), ("px0930", "09:30")):
            cut = d + pd.Timedelta(t + ":00")
            gg = g[g["end"] <= cut]
            r[key] = gg["close"].iloc[-1] if len(gg) and gg["end"].iloc[-1] == cut else np.nan
        for key, hm in (("open1400", 1400), ("open1455", 1455)):
            gg = g[g["hm"] == hm]
            r[key] = gg["open"].iloc[0] if len(gg) else np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index("date")


# ── 체결 엔진 ──────────────────────────────────────────────────────────

def trade_table(snap_sig, snap_trd, dly_sig, dly_trd, sig_key, ent_key, direction, slip_ticks):
    """하루 1회. 신호 종목의 전일 종가→신호 시각 수익률로 판단, 거래 종목을 진입 시각 시가+슬립에 사서
    당일 종가 단일가(스프레드 0)에 판다. 반환: 거래 DataFrame."""
    s = snap_sig.join(dly_sig, how="inner", rsuffix="_d")
    t = snap_trd.join(dly_trd, how="inner", rsuffix="_d")
    # 기준 불일치 제외 (일봉 시가 vs 분봉 첫 시가)
    s = s[(s["first_open"] / s["open"] - 1).abs() <= MISMATCH]
    t = t[(t["first_open"] / t["open"] - 1).abs() <= MISMATCH]
    x = s[["px10" if sig_key == "10" else "px0930", "prev_close"]].rename(
        columns={"px10": "sig_px", "px0930": "sig_px", "prev_close": "sig_prev"}).join(
        t[[ent_key, "close", "prev_close"]].rename(columns={ent_key: "ent_open"}), how="inner").dropna()
    x["sig"] = x["sig_px"] / x["sig_prev"] - 1
    if direction == +1:
        x = x[x["sig"] > 0]
    elif direction == -1:
        x = x[x["sig"] < 0]
    x = x[x["ent_open"] < x["prev_close"] * LIMIT_UP]      # 상한가 잠김이면 못 산다
    tk = x["ent_open"].map(tick)
    x["ent"] = x["ent_open"] + slip_ticks * tk
    x["ext"] = x["close"]                                  # 15:30 종가 단일가, 스프레드 0
    x["gross"] = x["ext"] / x["ent_open"] - 1              # 비용 전(중간가 기준)
    x["net"] = x["ext"] * (1 - FEE - TAX_ETF) / (x["ent"] * (1 + FEE)) - 1
    return x.reset_index()


# ── 통계 ──────────────────────────────────────────────────────────────

def boot(net, dates, n=10000, seed=0):
    s = pd.DataFrame({"d": dates, "x": net}).groupby("d")["x"].agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(s), (n, len(s)))
    bs = s["sum"].to_numpy()[k].sum(1) / s["size"].to_numpy()[k].sum(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5), (bs <= 0).mean()


def sim(x, init=INIT, div_tax=0.0):
    """10만원, 정수 주, 하루 1회, 매번 전액. 반환 (최종, 실제 매매 횟수, 평균 투자비율)."""
    cash, n, used = float(init), 0, []
    for _, r in x.sort_values("date").iterrows():
        q = int(cash // (r["ent"] * (1 + FEE)))
        if q < 1:
            continue
        cost = q * r["ent"] * (1 + FEE)
        pnl = q * r["ext"] * (1 - FEE) - cost
        if div_tax and pnl > 0:
            pnl *= (1 - div_tax)
        used.append(cost / cash)
        cash += pnl
        n += 1
    return round(cash), n, (np.mean(used) if used else np.nan)


def summarize(name, tier, x, div_tax=0.0):
    row = {"tier": tier, "variant": name, "n": len(x)}
    if len(x) < 3:
        return row
    net = x["net"].to_numpy()
    if div_tax:
        net = np.where(net > 0, net * (1 - div_tax), net)
    dates = x["date"].to_numpy()
    lo, hi, p0 = boot(net, dates)
    ud = np.sort(np.unique(dates))
    cut = ud[len(ud) // 2]
    fin, nt, used = sim(x, div_tax=div_tax)
    row.update({
        "days": len(ud), "first": str(pd.Timestamp(ud[0]).date()), "last": str(pd.Timestamp(ud[-1]).date()),
        "win_rate": (net > 0).mean(), "gross_mean_%": x["gross"].mean() * 100, "net_mean_%": net.mean() * 100,
        "net_median_%": np.median(net) * 100, "net_sd_%": net.std() * 100,
        "ci_lo_%": lo * 100, "ci_hi_%": hi * 100, "p_le0": p0,
        "h1_%": net[dates < cut].mean() * 100, "h2_%": net[dates >= cut].mean() * 100,
        "t_stat": net.mean() / (net.std(ddof=1) / np.sqrt(len(net))),
        "breakeven_cost_%": (x["gross"].mean()) * 100,
        "sim_final": fin, "sim_trades": nt, "sim_invested": used,
    })
    row["pass"] = bool(row["net_mean_%"] > 0 and p0 < ALPHA and row["h1_%"] > 0 and row["h2_%"] > 0 and fin > INIT)
    return row


# ── 합성 검증 ─────────────────────────────────────────────────────────

def selftest():
    d0, d1 = pd.Timestamp("2030-01-02"), pd.Timestamp("2030-01-03")
    # 60분봉 2일. d1: 09시봉 종가 10,100(전일 종가 10,000 → +1%), 14시봉 시가 10,200, 종가(일봉) 10,300
    rows = []
    for d, o9, c9, o14 in ((d0, 10000, 9900, 9950), (d1, 10000, 10100, 10200)):
        for h in range(9, 15):
            o = {9: o9, 14: o14}.get(h, c9)
            c = {9: c9}.get(h, o)
            rows.append({"dt": d + pd.Timedelta(hours=h), "open": o, "close": c})
    bars = pd.DataFrame(rows)
    dly = pd.DataFrame({"open": [10000, 10000], "close": [10000, 10300]}, index=[d0, d1])
    dly["prev_close"] = [np.nan, 10000]
    snap = snapshots(bars, 60)
    assert snap.loc[d1, "px10"] == 10100 and snap.loc[d1, "open1400"] == 10200, snap
    x = trade_table(snap, snap, dly, dly, "10", "open1400", +1, 0.5)
    assert len(x) == 1, x                                 # d0는 전일 종가 없음 → 제외
    exp = 10300 * (1 - FEE) / ((10200 + 2.5) * (1 + FEE)) - 1
    assert abs(x["net"].iloc[0] - exp) < 1e-12, (x["net"].iloc[0], exp)
    # 음(-) 신호일은 +1 규칙에서 빠지고 -1 규칙에서 잡혀야 한다
    dly2 = dly.copy(); dly2["prev_close"] = [np.nan, 10200]   # d1 신호 10100/10200-1 < 0
    assert len(trade_table(snap, snap, dly2, dly2, "10", "open1400", +1, 0.5)) == 0
    assert len(trade_table(snap, snap, dly2, dly2, "10", "open1400", -1, 0.5)) == 1
    # 상한가: 진입 시가 ≥ 전일 종가×1.295 이면 매수 불가
    dly3 = dly.copy(); dly3["prev_close"] = [np.nan, 7800]    # 10200/7800 = 1.3077
    assert len(trade_table(snap, snap, dly3, dly3, "10", "open1400", +1, 0.5)) == 0
    # 기준 불일치 제외
    dly4 = dly.copy(); dly4.loc[d1, "open"] = 10100          # 분봉 첫 시가 10000과 1% 차이
    assert len(trade_table(snap, snap, dly4, dly4, "10", "open1400", +1, 0.5)) == 0
    # 룩어헤드: px10은 10:00 이전에 끝난 봉만. 5분봉에서 10:00 봉 종가가 섞이면 안 된다
    r5 = [{"dt": d1 + pd.Timedelta(hours=9, minutes=m), "open": 100 + m, "close": 100 + m + 1} for m in range(0, 390, 5)]
    s5 = snapshots(pd.DataFrame(r5), 5)
    assert s5.loc[d1, "px10"] == 100 + 55 + 1, s5      # 09:55 봉 종가
    assert s5.loc[d1, "px0930"] == 100 + 25 + 1        # 09:25 봉 종가
    assert s5.loc[d1, "open1400"] == 100 + 300 and s5.loc[d1, "open1455"] == 100 + 355
    # 틱
    assert tick(1999) == 1 and tick(2000) == 5
    # 시뮬: 10만원, 가격 30,000 → 3주
    xs = pd.DataFrame({"date": [d1], "ent": [30000.0], "ext": [30300.0]})
    fin, n, _ = sim(xs)
    assert n == 1 and fin == round(INIT + 3 * 30300 * (1 - FEE) - 3 * 30000 * (1 + FEE))
    print("selftest OK (9 checks)")


# ── 실행 ──────────────────────────────────────────────────────────────

def load_tier(tier):
    out = {}
    for c in CODES:
        if tier == "60m":
            b, bm = yahoo(c, "60m", "730d"), 60
        elif tier == "5m":
            b, bm = yahoo(c, "5m", "60d"), 5
        else:
            b, bm = naver_1m(c), 1
        out[c] = snapshots(b[["dt", "open", "close"]], bm)
    return out


def main():
    t0 = time.time()
    selftest()
    dly = {c: daily(c) for c in CODES}

    # 데이터 점검: Yahoo 일봉 종가 = 네이버 1분봉 15:30 단일가 (ETF는 NXT 없음)
    chk = []
    for c in CODES:
        m = naver_1m(c)
        m = m[m["dt"].dt.strftime("%H%M") == "1530"].assign(date=lambda z: z["dt"].dt.normalize()).set_index("date")
        j = m[["close"]].join(dly[c][["close"]], rsuffix="_y", how="inner")
        chk.append({"code": c, "days": len(j), "close_match": (j["close"] == j["close_y"]).mean()})
    chk = pd.DataFrame(chk)
    print(chk.to_string(index=False))
    chk.to_csv(os.path.join(OUT, "check_close.csv"), index=False)

    rows, trades = [], []
    tiers = {t: load_tier(t) for t in ("60m", "5m", "1m")}
    for tier, snaps in tiers.items():
        for name, trd, sg, sk, ek, dr in VARIANTS:
            if tier == "60m" and ek == "open1455":
                continue                               # 60분봉으로는 09:30·14:55를 못 만든다
            for sl in (0.0, 0.5, 1.0, 2.0):
                x = trade_table(snaps[sg], snaps[trd], dly[sg], dly[trd], sk, ek, dr, sl)
                r = summarize(name, tier, x)
                r["slip_ticks"] = sl
                rows.append(r)
                if sl == SLIP_TICKS:
                    trades.append(x.assign(tier=tier, variant=name))
                    if dr == -1:
                        r2 = summarize(name + " [이익 15.4% 과세]", tier, x, div_tax=DIV_TAX)
                        r2["slip_ticks"] = sl
                        rows.append(r2)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "summary_all.csv"), index=False, encoding="utf-8-sig")
    tr = pd.concat(trades, ignore_index=True)
    tr.to_csv(os.path.join(OUT, "trades.csv"), index=False, encoding="utf-8-sig")

    base = res[res["slip_ticks"] == SLIP_TICKS]
    cols = ["tier", "variant", "n", "days", "win_rate", "gross_mean_%", "net_mean_%", "ci_lo_%", "ci_hi_%",
            "p_le0", "h1_%", "h2_%", "sim_final", "sim_trades", "pass"]
    pd.set_option("display.width", 250)
    print(base[cols].round(4).to_string(index=False))
    base[cols].to_csv(os.path.join(OUT, "summary.csv"), index=False, encoding="utf-8-sig")

    # 5분봉 설계/검증 분할 (앞 30일 / 뒤)
    sp = []
    for name in tr["variant"].unique():
        x = tr[(tr["tier"] == "5m") & (tr["variant"] == name)]
        ud = np.sort(tr.loc[tr["tier"] == "5m", "date"].unique())
        if len(x) == 0:
            continue
        allday = np.sort(pd.to_datetime(list(tiers["5m"]["278530"].index)))
        cut = allday[30] if len(allday) > 30 else allday[-1]
        for half, xx in (("design(앞30일)", x[x["date"] < cut]), ("validation(뒤)", x[x["date"] >= cut])):
            r = summarize(name, "5m " + half, xx)
            sp.append(r)
    sp = pd.DataFrame(sp)
    sp.to_csv(os.path.join(OUT, "split_5m.csv"), index=False, encoding="utf-8-sig")
    print(sp[[c for c in cols if c in sp.columns]].round(4).to_string(index=False))

    # 60분봉 연도별 (주 설계·대조군)
    yr = []
    for name in tr["variant"].unique():
        x = tr[(tr["tier"] == "60m") & (tr["variant"] == name)]
        for y, g in x.groupby(pd.to_datetime(x["date"]).dt.year):
            yr.append({"variant": name, "year": y, "n": len(g), "net_mean_%": g["net"].mean() * 100,
                       "gross_mean_%": g["gross"].mean() * 100, "win_rate": (g["net"] > 0).mean()})
    yr = pd.DataFrame(yr)
    yr.to_csv(os.path.join(OUT, "by_year_60m.csv"), index=False, encoding="utf-8-sig")
    print(yr.round(4).to_string(index=False))

    # 60분봉·5분봉 겹치는 날 가격 일치 확인
    a, b5 = tiers["60m"]["278530"], tiers["5m"]["278530"]
    j = a[["px10", "open1400"]].join(b5[["px10", "open1400"]], rsuffix="_5m", how="inner").dropna()
    cons = {"days": len(j), "px10_equal": (j["px10"] == j["px10_5m"]).mean(),
            "open1400_equal": (j["open1400"] == j["open1400_5m"]).mean(),
            "px10_maxdiff_%": ((j["px10"] / j["px10_5m"] - 1).abs().max() * 100),
            "open1400_maxdiff_%": ((j["open1400"] / j["open1400_5m"] - 1).abs().max() * 100)}
    print("60m vs 5m 일치:", cons)
    pd.DataFrame([cons]).to_csv(os.path.join(OUT, "check_60m_vs_5m.csv"), index=False)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
