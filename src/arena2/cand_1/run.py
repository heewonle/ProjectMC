# -*- coding: utf-8 -*-
"""Arena2 후보 1 — 외부·달력 신호로 지수 ETF의 '시가 단일가 → 종가 단일가' 방향 맞히기

방향(BRIEF 보완점 3·5): 장중 모멘텀은 정보 0이었다. 대신 한국 장 시작 전에 이미 확정된 외부·달력 정보
(미국 전일 정규장 수익, 원/달러, 요일, 월말·월초, 옵션만기, 전일 수익)로 '오늘 장중(시가→종가)이 오를 날'을 고른다.
체결은 시가 단일가 매수 → 당일 종가 단일가 매도. 두 단일가 모두 스프레드 0이라 비용은 수수료 0.03%뿐이고,
Yahoo 일봉(시가=시가 단일가, 종가=종가 단일가)으로 9~10년을 검정할 수 있다(보완점 8).

──────────────── 사전 고정 파라미터 (결과를 보기 전에 고정) ────────────────
상품        : 278530 KODEX 200TR, 229200 KODEX 코스닥150 (거래세 0, 1배, 10만원으로 매수 가능)
체결        : 오늘 시가(Yahoo 일봉 open) 매수, 오늘 종가(Yahoo 일봉 close) 매도. 스프레드 0, 수수료 편도 0.015%
결정 시각   : 08:30 KST (시가 단일가 주문 마감 08:59 이전). 이 시각에 확정된 정보만 사용
  - 미국 ^GSPC : 뉴욕 날짜 t < 한국 날짜 d 인 마지막 정규장 종가→종가 수익 (t의 마감은 d의 05:00/06:00 KST)
  - 원/달러 KRW=X: 런던 날짜 t ≤ d-2 인 마지막 두 봉의 종가 변화 (봉 끝이 d 08:00 KST 무렵이라 하루 더 늦춤, 보수적)
  - 전일 수익 : 해당 ETF 전일 종가/전전일 종가 - 1
  - 달력      : 한국 거래일 달력(사후 관측 달력이지만 휴장일은 미리 공지되므로 결정 시각에 알 수 있음)
변형 메뉴(상품마다 16개 × 2 = 32, 모두 '해당하는 날만 매수'):
  A0 매일 | U+ 미국>0 | U- 미국<0 | U2+ 미국≥+1% | U2- 미국≤-1%
  TOM 월말 마지막 거래일 + 월초 3거래일 | MON TUE WED THU FRI | OPX 월물 옵션만기(둘째 목요일, 휴장이면 직전 거래일)
  K+ 전일 수익>0 | K- 전일 수익<0 | X+ 원/달러 상승(원화 약세) | X- 원/달러 하락
보조(탐색, 60분봉 3년): 시가 갭 부호 → 10:00 가격(09:00봉 종가)+0.5틱 매수 → 종가 단일가. GP 갭>0 / GN 갭<0, 상품 2개 = 4개
본페로니: 전체 36개, α = 0.05/36
주 판정 절차(사전 등록 — 튜닝이 있으므로 시간순 분할):
  설계 구간 = 2021-12-31 이전, 검증 구간 = 2022-01-01 이후.
  설계 구간에서 32개 중 n ≥ 100 이면서 회당 순수익이 가장 큰 규칙 1개를 고른다(A0 포함).
  그 규칙을 검증 구간에 그대로 적용해 판정:
    합격 = 회당 순 > 0 AND 일자 부트스트랩 P(≤0) < 0.05 AND 검증 전반·후반 모두 양수 AND 10만원 시뮬 > 10만원
  추가로 전 구간 36개 중 α=0.05/36을 넘는 것이 있는지 보고(해석용).
데이터 필터: 거래량 0 또는 OHLC 결측인 날 제외. 60분봉이 있는 기간은 일봉 시가와 60분 09:00봉 시가가
  0.2% 넘게 다르면 그날 제외(BRIEF 함정 6). 한국 일봉은 Yahoo(KRX 종가), 네이버 일봉 금지.
출력: results/arena2/cand_1/*.csv, 새 데이터 results/arena2/cand_1/data/
"""
import os, sys, time
import numpy as np, pandas as pd, requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
OUT = os.path.join(ROOT, "results", "arena2", "cand_1")
DATA = os.path.join(OUT, "data")
SRC = os.path.join(ROOT, "results", "arena", "final", "data")   # 읽기 전용 (ETF 일봉·60분봉)
os.makedirs(DATA, exist_ok=True)

FEE = 0.00015
SPLIT = pd.Timestamp("2022-01-01")
MIN_N_DESIGN = 100
N_VAR = 36
ALPHA = 0.05 / N_VAR
INIT = 100_000
MISMATCH = 0.002
US_BIG = 0.01
CODES = {"278530": "KODEX 200TR", "229200": "KODEX 코스닥150"}
RULES = ["A0", "U+", "U-", "U2+", "U2-", "TOM", "MON", "TUE", "WED", "THU", "FRI", "OPX", "K+", "K-", "X+", "X-"]
H = {"User-Agent": "Mozilla/5.0"}


def tick(p):
    return 1.0 if p < 2000 else 5.0


# ── 데이터 ────────────────────────────────────────────────────────────
def fetch_ext(sym):
    """Yahoo 일봉. 날짜는 거래소 현지 날짜(^GSPC 뉴욕, KRW=X 런던)."""
    p = os.path.join(DATA, sym.replace("^", "").replace("=", "_") + "_1d.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    for i in range(4):
        try:
            r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
                             params={"period1": 1420070400, "period2": int(time.time()), "interval": "1d"},
                             headers=H, timeout=30)
            if r.status_code == 200:
                break
        except Exception:
            pass
        time.sleep(1 + i)
    j = r.json()["chart"]["result"][0]
    tz = j["meta"]["exchangeTimezoneName"]
    q = j["indicators"]["quote"][0]
    dt = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert(tz)
    f = pd.DataFrame({"date": dt.tz_localize(None).normalize(), "close": q["close"], "tz": tz}).dropna(subset=["close"])
    f = f.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    f.to_parquet(p, index=False)
    return f


def kr_daily(code):
    d = pd.read_parquet(os.path.join(SRC, f"{code}_1d.parquet")).copy()
    d["date"] = d["dt"].dt.normalize()
    d = d.drop_duplicates("date", keep="last").sort_values("date")
    d = d[(d["volume"] > 0) & d[["open", "close"]].notna().all(1)]
    return d.set_index("date")[["open", "high", "low", "close", "volume"]]


def kr_60m(code):
    b = pd.read_parquet(os.path.join(SRC, f"{code}_60m.parquet")).copy()
    b["date"] = b["dt"].dt.normalize()
    return b


# ── 신호 (벡터화) ──────────────────────────────────────────────────────
def last_before(ext, dates, lag_days):
    """각 한국 날짜 d에 대해 ext 날짜 ≤ d - lag_days 인 마지막 두 봉의 종가 변화."""
    e = ext[["date", "close"]].copy()
    e["ret"] = e["close"].pct_change()
    e["edate"] = e["date"]
    k = pd.DataFrame({"key": pd.DatetimeIndex(dates) - pd.Timedelta(days=lag_days), "d": dates})
    m = pd.merge_asof(k.sort_values("key"), e[["date", "ret", "edate"]].rename(columns={"date": "key"}),
                      on="key", direction="backward", allow_exact_matches=True)
    return m.set_index("d")[["ret", "edate"]].reindex(dates)


def calendar(dates):
    s = pd.Series(pd.DatetimeIndex(dates), index=dates)
    ym = s.dt.to_period("M")
    rank_fwd = s.groupby(ym).cumcount()                       # 0 = 월 첫 거래일
    rank_bwd = s.groupby(ym).cumcount(ascending=False)        # 0 = 월 마지막 거래일
    tom = (rank_fwd < 3) | (rank_bwd == 0)
    # 월물 옵션만기: 둘째 목요일, 휴장이면 그 직전 거래일
    opx = pd.Series(False, index=dates)
    idx = pd.DatetimeIndex(dates)
    for per in ym.unique():
        first = per.to_timestamp()
        thu = first + pd.Timedelta(days=(3 - first.weekday()) % 7 + 7)
        c = idx[idx <= thu]
        if len(c) and c[-1].to_period("M") == per:
            opx[c[-1]] = True
    return pd.DataFrame({"tom": tom.values, "opx": opx.values, "dow": idx.weekday}, index=dates)


def build_signals(kr, us, fx):
    dates = kr.index
    u = last_before(us, dates, 1)          # 뉴욕 날짜 ≤ d-1 (= t < d)
    x = last_before(fx, dates, 2)          # 런던 날짜 ≤ d-2
    cal = calendar(dates)
    k = kr["close"].pct_change().shift(1)  # 전일 종가/전전일 종가
    s = pd.DataFrame(index=dates)
    s["us"], s["us_date"], s["fx"], s["fx_date"], s["kprev"] = u["ret"], u["edate"], x["ret"], x["edate"], k
    s = s.join(cal)
    return s


def rule_mask(s, rule):
    return {
        "A0": pd.Series(True, index=s.index),
        "U+": s["us"] > 0, "U-": s["us"] < 0, "U2+": s["us"] >= US_BIG, "U2-": s["us"] <= -US_BIG,
        "TOM": s["tom"], "OPX": s["opx"],
        "MON": s["dow"] == 0, "TUE": s["dow"] == 1, "WED": s["dow"] == 2, "THU": s["dow"] == 3, "FRI": s["dow"] == 4,
        "K+": s["kprev"] > 0, "K-": s["kprev"] < 0, "X+": s["fx"] > 0, "X-": s["fx"] < 0,
    }[rule].fillna(False).astype(bool)


def signals_one_day(d, kr, us, fx):
    """한 날짜의 신호를 '결정 시각까지 알 수 있는 데이터만' 잘라서 직접 계산 (교란 검사 기준)."""
    ush = us[us["date"] <= d - pd.Timedelta(days=1)]
    fxh = fx[fx["date"] <= d - pd.Timedelta(days=2)]
    krh = kr[kr.index < d]
    ur = ush["close"].iloc[-1] / ush["close"].iloc[-2] - 1
    xr = fxh["close"].iloc[-1] / fxh["close"].iloc[-2] - 1
    kp = krh["close"].iloc[-1] / krh["close"].iloc[-2] - 1 if len(krh) >= 2 else np.nan
    return ur, xr, kp


# ── 수익·통계 ─────────────────────────────────────────────────────────
def net_ret(ent, ext, fee=FEE):
    return ext * (1 - fee) / (ent * (1 + fee)) - 1


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 3:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)   # 한 상품 = 하루 1건 → 일자 부트스트랩
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5), (bs <= 0).mean()


def sim(ent, ext, init=INIT, fee=FEE):
    cash, peak, mdd, n = float(init), float(init), 0.0, 0
    for e, c in zip(ent, ext):
        q = int(cash // (e * (1 + fee)))
        if q < 1:
            continue
        cash += q * c * (1 - fee) - q * e * (1 + fee)
        n += 1
        peak = max(peak, cash)
        mdd = min(mdd, cash / peak - 1)
    return round(cash), n, mdd


def summarize(t, label):
    t = t.sort_index()
    n = len(t)
    row = {"sample": label, "n": n}
    if n < 3:
        return row
    net = t["net"].to_numpy()
    lo, hi, p0 = boot(net)
    h = n // 2
    fin, nt, mdd = sim(t["ent"].to_numpy(), t["ext"].to_numpy())
    row.update({"first": t.index[0].date(), "last": t.index[-1].date(), "hit_%": (net > 0).mean() * 100,
                "gross_%": t["gross"].mean() * 100, "net_%": net.mean() * 100, "ci_lo_%": lo * 100,
                "ci_hi_%": hi * 100, "p_le0": p0, "h1_%": net[:h].mean() * 100, "h2_%": net[h:].mean() * 100,
                "sim_final": fin, "sim_trades": nt, "sim_mdd_%": mdd * 100})
    return row


def trades_daily(kr, sig, rule, ok):
    m = rule_mask(sig, rule) & ok
    t = kr.loc[m, ["open", "close"]].rename(columns={"open": "ent", "close": "ext"})
    t["gross"] = t["ext"] / t["ent"] - 1
    t["net"] = net_ret(t["ent"], t["ext"])
    return t


def gap_trades(kr, b60, sign):
    """60분봉: 갭 = 09:00봉 시가/전일 종가 - 1 (09:00 확정). 진입 = 10:00 가격(09:00봉 종가) + 0.5틱, 청산 = 일봉 종가."""
    rows = []
    prev_close = kr["close"].shift(1)
    for d, g in b60.groupby("date"):
        g = g.sort_values("dt")
        if d not in kr.index or pd.isna(prev_close.get(d)) or g["dt"].iloc[0].hour != 9:
            continue
        o = g["open"].iloc[0]
        if abs(o / kr.at[d, "open"] - 1) > MISMATCH:
            continue
        gap = o / prev_close[d] - 1
        if np.sign(gap) != sign:
            continue
        ent = g["close"].iloc[0] + 0.5 * tick(g["close"].iloc[0])
        ext = kr.at[d, "close"]
        rows.append((d, ent, ext, gap))
    t = pd.DataFrame(rows, columns=["date", "ent", "ext", "gap"]).set_index("date")
    t["gross"] = t["ext"] / (t["ent"] - 0.5 * t["ent"].map(tick)) - 1
    t["net"] = net_ret(t["ent"], t["ext"])
    return t


def mismatch_ok(kr, b60):
    first = b60.sort_values("dt").groupby("date")["open"].first()
    ok = pd.Series(True, index=kr.index)
    common = first.index.intersection(kr.index)
    bad = (first[common] / kr.loc[common, "open"] - 1).abs() > MISMATCH
    ok[bad[bad].index] = False
    return ok


# ── 자체 검사 ─────────────────────────────────────────────────────────
def selftest(kr, us, fx, sig):
    res = []
    # 1) 비용: 시가=종가면 순수익 = -(수수료 왕복)
    r = net_ret(10000.0, 10000.0)
    res.append(("비용 엔진: 시가=종가 → -0.03%", abs(r - (-(1 - (1 - FEE) / (1 + FEE)))) < 1e-12 and abs(r + 0.0003) < 2e-6))
    # 2) 정수 주 시뮬: 40,000원 2주, 가격 불변이면 수수료만 빠짐
    fin, n, _ = sim(np.array([40000.0]), np.array([40000.0]))
    res.append(("시뮬: 정수 2주, 수수료 24원", fin == 100000 - 24 and n == 1))
    fin, n, _ = sim(np.array([150000.0]), np.array([160000.0]))
    res.append(("시뮬: 1주 못 사면 거래 없음", fin == 100000 and n == 0))
    # 3) 룩어헤드 교란: 결정 시각 이후 데이터를 망가뜨려도 벡터화 신호와 같아야 한다
    rng = np.random.default_rng(7)
    days = rng.choice(sig.index[10:], 150, replace=False)
    ok = True
    for d in days:
        d = pd.Timestamp(d)
        us2 = us.copy(); fx2 = fx.copy(); kr2 = kr.copy()
        us2.loc[us2["date"] >= d, "close"] *= rng.uniform(0.5, 1.5, (us2["date"] >= d).sum())
        fx2.loc[fx2["date"] >= d - pd.Timedelta(days=1), "close"] *= 1.3
        kr2.loc[kr2.index >= d, ["open", "close"]] *= 1.7
        ur, xr, kp = signals_one_day(d, kr2, us2, fx2)
        s = sig.loc[d]
        ok &= np.isclose(ur, s["us"]) and np.isclose(xr, s["fx"]) and np.isclose(kp, s["kprev"])
        # 벡터화 경로 자체도 교란 데이터로 다시 계산해 같은지
        s2 = build_signals(kr2, us2, fx2).loc[d]
        ok &= np.isclose(s2["us"], s["us"]) and np.isclose(s2["fx"], s["fx"]) and np.isclose(s2["kprev"], s["kprev"])
    res.append(("룩어헤드 교란(150일): 미래 데이터 변경 → 신호 불변", bool(ok)))
    # 4) 미국 날짜 정렬: 사용한 뉴욕 날짜는 항상 한국 날짜보다 이르다, 런던 날짜는 2일 이상 이르다
    res.append(("미국 날짜 < 한국 날짜", bool((sig["us_date"].dropna() < sig.index[sig["us_date"].notna()]).all())))
    res.append(("런던 날짜 ≤ 한국 날짜-2", bool(((sig.index[sig["fx_date"].notna()] - sig["fx_date"].dropna()).dt.days >= 2).all())))
    # 5) 합성: 한국 장중 수익이 '같은 뉴욕 날짜(미래)' 미국 수익에 좌우되게 만들면, 올바른 신호는 아무것도 못 봐야 하고
    #    미래 신호를 쓰면 크게 보여야 한다(정렬이 누수 없이 작동하는지)
    sd = pd.bdate_range("2018-01-01", periods=1500)
    rs = np.random.default_rng(3)
    usr = rs.normal(0, 0.01, len(sd))
    us_s = pd.DataFrame({"date": sd, "close": 100 * np.cumprod(1 + usr)})
    fx_s = pd.DataFrame({"date": sd, "close": 1000 * np.cumprod(1 + rs.normal(0, 0.003, len(sd)))})
    oc = 0.004 * np.sign(usr) + rs.normal(0, 0.002, len(sd))        # 같은 날짜 미국 수익(결정 시각엔 모름)
    op = 10000 * np.cumprod(1 + rs.normal(0, 0.005, len(sd)))
    kr_s = pd.DataFrame({"open": op, "high": op, "low": op, "close": op * (1 + oc), "volume": 1.0}, index=sd)
    sg = build_signals(kr_s, us_s, fx_s)
    ok_s = pd.Series(True, index=sd)
    tu = trades_daily(kr_s, sg, "U+", ok_s)["gross"].mean()
    ta = trades_daily(kr_s, sg, "A0", ok_s)["gross"].mean()
    res.append(("합성(미래 의존): 올바른 U+는 A0와 차이 < 0.05%p", abs(tu - ta) < 0.0005))
    # 반대로 '전일 뉴욕' 수익에 좌우되게 만들면 U+가 크게 잡혀야 한다
    oc2 = 0.004 * np.sign(np.r_[0, usr[:-1]]) + rs.normal(0, 0.002, len(sd))
    kr_s2 = kr_s.copy(); kr_s2["close"] = op * (1 + oc2)
    sg2 = build_signals(kr_s2, us_s, fx_s)
    tu2 = trades_daily(kr_s2, sg2, "U+", ok_s)["gross"].mean()
    res.append(("합성(전일 의존 심음): U+ ≈ +0.4% 검출", abs(tu2 - 0.004) < 0.0008))
    # 6) 옵션만기 달력: 2024-03-14(둘째 목), 2025-10 (둘째 목 10/09 한글날 휴장 → 직전 거래일)
    cal = calendar(kr.index)
    o = cal.index[cal["opx"]]
    c1 = pd.Timestamp("2024-03-14") in o
    oct25 = [x for x in o if x.year == 2025 and x.month == 10]
    c2 = len(oct25) == 1 and oct25[0] < pd.Timestamp("2025-10-09")
    res.append((f"옵션만기 달력(2024-03-14, 2025-10 → {oct25[0].date() if oct25 else None})", c1 and c2))
    # 7) TOM: 매월 4일
    tm = cal[cal["tom"]].groupby(cal[cal["tom"]].index.to_period("M")).size()
    res.append(("TOM: 완결 월마다 4거래일", bool((tm.iloc[1:-1] == 4).all())))
    return res


# ── 메인 ─────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    us, fx = fetch_ext("^GSPC"), fetch_ext("KRW=X")
    out_all, sels, trades_out = [], [], []
    tests = []
    per = {}
    for code in CODES:
        kr = kr_daily(code)
        b60 = kr_60m(code)
        ok = mismatch_ok(kr, b60)
        sig = build_signals(kr, us, fx)
        ok &= sig["us"].notna() & sig["fx"].notna()
        ok.iloc[:2] = False
        per[code] = (kr, b60, sig, ok)
        if code == "278530":
            tests = selftest(kr, us, fx, sig)
        for rule in RULES:
            t = trades_daily(kr, sig, rule, ok)
            for lab, tt in (("full", t), ("design", t[t.index < SPLIT]), ("valid", t[t.index >= SPLIT])):
                r = summarize(tt, lab); r.update({"code": code, "rule": rule}); out_all.append(r)
            tt = t.copy(); tt["code"] = code; tt["rule"] = rule; trades_out.append(tt.reset_index())
        for sgn, nm in ((1, "GP"), (-1, "GN")):
            t = gap_trades(kr, b60, sgn)
            r = summarize(t, "full60m"); r.update({"code": code, "rule": nm}); out_all.append(r)
            h = t.index[len(t) // 2]
            for lab, tt in (("design", t[t.index < h]), ("valid", t[t.index >= h])):
                r = summarize(tt, lab + "60m"); r.update({"code": code, "rule": nm}); out_all.append(r)
    res = pd.DataFrame(out_all)
    cols = ["code", "rule", "sample", "n", "first", "last", "hit_%", "gross_%", "net_%", "ci_lo_%", "ci_hi_%",
            "p_le0", "h1_%", "h2_%", "sim_final", "sim_trades", "sim_mdd_%"]
    res = res[cols]
    res["bonf_pass"] = (res["net_%"] > 0) & (res["p_le0"] < ALPHA)
    res.to_csv(os.path.join(OUT, "variants.csv"), index=False, encoding="utf-8-sig")
    pd.concat(trades_out).to_csv(os.path.join(OUT, "trades.csv"), index=False, encoding="utf-8-sig")

    # 주 판정: 설계 구간 최고 → 검증
    des = res[(res["sample"] == "design") & (res["n"] >= MIN_N_DESIGN)].sort_values("net_%", ascending=False)
    best = des.iloc[0]
    val = res[(res["sample"] == "valid") & (res["code"] == best["code"]) & (res["rule"] == best["rule"])].iloc[0]
    passed = (val["net_%"] > 0) and (val["p_le0"] < 0.05) and (val["h1_%"] > 0) and (val["h2_%"] > 0) \
        and (val["sim_final"] > INIT)
    # 설계 구간 순위 상위 5와 그 검증값 (선택이 얼마나 운이었는지)
    top = des.head(5)[["code", "rule", "n", "net_%", "p_le0"]].merge(
        res[res["sample"] == "valid"][["code", "rule", "n", "net_%", "p_le0", "h1_%", "h2_%", "sim_final"]],
        on=["code", "rule"], suffixes=("_design", "_valid"))
    top.to_csv(os.path.join(OUT, "selection.csv"), index=False, encoding="utf-8-sig")
    # 순위 안정성: 설계 순위와 검증 순위의 스피어만
    dv = res[res["sample"].isin(["design", "valid"]) & res["rule"].isin(RULES)].pivot_table(
        index=["code", "rule"], columns="sample", values="net_%")
    rho = dv["design"].rank().corr(dv["valid"].rank())

    # 비용 민감도(선택 규칙, 검증): 수수료 0 / 0.0036% / 0.015%, 진입 0.5틱 추가
    kr, b60, sig, ok = per[best["code"]]
    t = trades_daily(kr, sig, best["rule"], ok)
    t = t[t.index >= SPLIT]
    sens = []
    for fee in (0.0, 0.000036, FEE):
        for slip in (0.0, 0.5):
            ent = t["ent"] + slip * t["ent"].map(tick)
            net = net_ret(ent, t["ext"], fee)
            lo, hi, p0 = boot(net.to_numpy())
            sens.append({"fee_%": fee * 100, "entry_slip_ticks": slip, "net_%": net.mean() * 100,
                         "ci_lo_%": lo * 100, "ci_hi_%": hi * 100, "p_le0": p0,
                         "sim_final": sim(ent.to_numpy(), t["ext"].to_numpy(), fee=fee)[0]})
    pd.DataFrame(sens).to_csv(os.path.join(OUT, "cost_sensitivity.csv"), index=False, encoding="utf-8-sig")

    # 연도별 (선택 규칙과 A0, 전 구간)
    yr = []
    for rule in dict.fromkeys([best["rule"], "A0"]):
        tt = trades_daily(kr, sig, rule, ok)
        for y, g in tt.groupby(tt.index.year):
            yr.append({"code": best["code"], "rule": rule, "year": y, "n": len(g), "net_%": g["net"].mean() * 100,
                       "gross_%": g["gross"].mean() * 100})
    pd.DataFrame(yr).to_csv(os.path.join(OUT, "by_year.csv"), index=False, encoding="utf-8-sig")

    # 미국 신호의 조건부 분해 (비용 전, 모든 날, 5분위)
    dec = []
    for code in CODES:
        kr, b60, sig, ok = per[code]
        g = (kr["close"] / kr["open"] - 1)[ok]
        s = sig.loc[ok, "us"]
        q = pd.qcut(s, 5, labels=False)
        for lab, msk in (("full", slice(None)), ("design", g.index < SPLIT), ("valid", g.index >= SPLIT)):
            gg, ss, qq = g[msk], s[msk], q[msk]
            dec.append({"code": code, "sample": lab, "n": len(gg), "corr_us_oc": ss.corr(gg),
                        **{f"q{i+1}_gross_%": gg[qq == i].mean() * 100 for i in range(5)}})
    pd.DataFrame(dec).to_csv(os.path.join(OUT, "us_quintiles.csv"), index=False, encoding="utf-8-sig")

    pd.DataFrame(tests, columns=["test", "pass"]).to_csv(os.path.join(OUT, "selftest.csv"), index=False, encoding="utf-8-sig")
    verdict = pd.DataFrame([{"selected_code": best["code"], "selected_rule": best["rule"],
                             "design_n": best["n"], "design_net_%": best["net_%"], "valid_n": val["n"],
                             "valid_net_%": val["net_%"], "valid_ci_lo_%": val["ci_lo_%"], "valid_ci_hi_%": val["ci_hi_%"],
                             "valid_p_le0": val["p_le0"], "valid_h1_%": val["h1_%"], "valid_h2_%": val["h2_%"],
                             "valid_sim_final": val["sim_final"], "valid_sim_mdd_%": val["sim_mdd_%"],
                             "rank_rho_design_valid": rho, "n_bonf_pass_any": int(res["bonf_pass"].sum()),
                             "PASS": passed}])
    verdict.to_csv(os.path.join(OUT, "verdict.csv"), index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    print("== 자체 검사"); [print(("PASS " if p else "FAIL ") + n) for n, p in tests]
    print("\n== 전 구간 / 설계 / 검증 (일봉 규칙)")
    show = ["code", "rule", "sample", "n", "hit_%", "gross_%", "net_%", "ci_lo_%", "ci_hi_%", "p_le0", "h1_%", "h2_%",
            "sim_final", "sim_mdd_%", "bonf_pass"]
    print(res[show].round(3).to_string(index=False))
    print("\n== 선택\n", top.round(3).to_string(index=False))
    print("\n== 판정\n", verdict.T.to_string())
    print("\n== 비용 민감도\n", pd.DataFrame(sens).round(4).to_string(index=False))
    print("\n== 미국 5분위\n", pd.DataFrame(dec).round(3).to_string(index=False))
    print(f"\n{time.time() - t0:.1f}s")
    if not all(p for _, p in tests):
        sys.exit("selftest 실패")


if __name__ == "__main__":
    main()
