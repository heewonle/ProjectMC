# -*- coding: utf-8 -*-
"""Arena 합성본 — 거래세 없는 지수 ETF '장 막판' 스캘핑 (기반: 후보 1, 이식: 후보 2·3)

과제: 10만원 롱 온리 개인에게 가장 적합한 스캘핑 방식 (results/arena/BRIEF.md)
세 후보가 독립적으로 같은 모양에 수렴했다 — 거래세 없는 1배 지수 ETF를 오후에 시장가로 사서
당일 종가 단일가(스프레드 0)에 판다. 왕복 ≈0.046%로 개별주(≈0.35%)의 1/8.

기반(후보 1)에서 그대로 가져온 것
  - snapshots(): px@T = 'T 이전에 끝난 마지막 봉의 종가'. 봉 길이와 무관한 불변식이라 60/5/1분봉에 같은 정의.
  - 기준 불일치(일봉 시가 vs 분봉 첫 시가 0.2%) 제외, 10시 개장일 제외, 상한가 차단, 슬리피지 격자, 정수 주 시뮬.
  - 판정: 주 설계 P를 60분봉 3년으로, 회당 순수익 > 0 AND 일자 부트스트랩 P(≤0) < α AND 전반·후반 양수
          AND 10만원 시뮬 > 10만원.
이식(후보 2) — 15:00 진입 변형(px1500 = 60분 14:00봉 종가), 상승일·하락일 조건부 분해와 상관,
          시가 단일가→종가 단일가 장기 기준선(일봉 10년), 시뮬 MDD.
이식(후보 3) — 룩어헤드 교란 검사(신호 시각 이후 봉을 바꿔도 신호 불변), 신호 5분위, 우대 수수료 민감도.
이식하지 않은 것 — 후보 2의 반틱 포함 gross 정의(비교 불가), α 0.05 단일 판정 / 후보 3의 전역 상태를 바꾸는
          selftest, 두 종목을 한 시계열로 섞은 양방향 변형, '5분봉 부호 일치'를 합격 조건에 넣는 것.

고정 파라미터 (후보 1 머리말 + 이식 변형. 이식 변형은 후보 2·3이 이미 결과를 본 설계라 사전 등록이 아니다)
  P  주 설계 : 278530, 신호 전일 KRX 종가 → 10:00 가격 > 0 → 14:00 시가 + 0.5틱 매수 → 15:30 종가 단일가 매도
  V1 대조군  : 278530, 매일 14:00 매수
  V2         : 229200, P와 같은 규칙
  V3         : 신호 < 0인 날 114800(인버스 1배) 14:00 매수
  V4         : 278530, 09:30 신호 → 14:55 진입 (5분·1분봉 전용)
  G1 (후보 3): 278530, 10시 신호 → 15:00 진입 (15:00 직전 체결가 + 0.5틱)
  G2 (후보 2): 229200, 14시 신호 → 15:00 진입
  G3         : 278530, 매일 15:00 진입 (G1의 대조군)
  α = 0.05 / 8 (변형 8개 본페로니). 판정은 P 하나로 하고 나머지는 해석용.
비용: 수수료 매수·매도 각 0.015%, 증권거래세 0(ETF), 진입 0.5틱(2,000원 미만 1원·이상 5원), 청산 스프레드 0.
출력: results/arena/final/*.csv, 데이터 results/arena/final/data/ (후보 1 캐시 복사본)
"""
import os, sys, json, time
import numpy as np, pandas as pd, requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
OUT = os.path.join(ROOT, "results", "arena", "final")
DATA = os.path.join(OUT, "data")
os.makedirs(DATA, exist_ok=True)

FEE = 0.00015
TAX_ETF = 0.0
SLIP_TICKS = 0.5
LIMIT_UP = 1.295
MISMATCH = 0.002
DIV_TAX = 0.154
ALPHA = 0.05 / 8
INIT = 100_000
CODES = {"278530": "KODEX 200TR", "229200": "KODEX 코스닥150", "114800": "KODEX 인버스"}
H = {"User-Agent": "Mozilla/5.0"}
SIG_TIMES = {"10": "10:00", "0930": "09:30", "14": "14:00"}
ENT_KEYS = ("open1400", "open1455", "px1500")        # px1500 = 15:00 직전 체결가(15:00 진입 기준가)

# (이름, 거래 종목, 신호 종목, 신호 키, 진입 키, 방향 +1/-1/0)
VARIANTS = [
    ("P  주설계 200TR 10시→14:00", "278530", "278530", "10", "open1400", +1),
    ("V1 대조군 200TR 매일 14:00", "278530", "278530", "10", "open1400", 0),
    ("V2 코스닥150 10시→14:00", "229200", "229200", "10", "open1400", +1),
    ("V3 인버스 음신호→14:00", "114800", "278530", "10", "open1400", -1),
    ("V4 200TR 09:30→14:55", "278530", "278530", "0930", "open1455", +1),
    ("G1 200TR 10시→15:00 (후보3)", "278530", "278530", "10", "px1500", +1),
    ("G2 코스닥150 14시→15:00 (후보2)", "229200", "229200", "14", "px1500", +1),
    ("G3 대조군 200TR 매일 15:00", "278530", "278530", "10", "px1500", 0),
]


def tick(p):
    return 1.0 if p < 2000 else 5.0


# ── 데이터 (후보 1과 동일) ─────────────────────────────────────────────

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


# ── 봉 → 일별 스냅샷 (기반의 불변식: px@T는 T 이전에 끝난 봉만) ──────────

def snapshots(bars, bm):
    b = bars.copy()
    b["date"] = b["dt"].dt.normalize()
    b["hm"] = b["dt"].dt.hour * 100 + b["dt"].dt.minute
    b = b[(b["hm"] >= 900) & (b["hm"] < 1520)].sort_values("dt")
    b["end"] = b["dt"] + pd.Timedelta(minutes=bm)
    rows = []
    for d, g in b.groupby("date"):
        if g["hm"].iloc[0] != 900:
            continue
        r = {"date": d, "first_open": g["open"].iloc[0]}
        for key, t in list(SIG_TIMES.items()) + [("1500", "15:00")]:
            cut = d + pd.Timedelta(t + ":00")
            gg = g[g["end"] <= cut]
            r["px" + key] = gg["close"].iloc[-1] if len(gg) and gg["end"].iloc[-1] == cut else np.nan
        for key, hm in (("open1400", 1400), ("open1455", 1455)):
            gg = g[g["hm"] == hm]
            r[key] = gg["open"].iloc[0] if len(gg) else np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index("date")


# ── 체결 엔진 ──────────────────────────────────────────────────────────

def day_table(snap_sig, snap_trd, dly_sig, dly_trd, sig_key, ent_key):
    """모든 날(신호 조건 전): 신호 수익률 sig와 진입 기준가 ent_ref, 종가. 분해·5분위에도 쓴다."""
    s = snap_sig.join(dly_sig, how="inner", rsuffix="_d")
    t = snap_trd.join(dly_trd, how="inner", rsuffix="_d")
    s = s[(s["first_open"] / s["open"] - 1).abs() <= MISMATCH]
    t = t[(t["first_open"] / t["open"] - 1).abs() <= MISMATCH]
    x = s[["px" + sig_key, "prev_close"]].rename(columns={"px" + sig_key: "sig_px", "prev_close": "sig_prev"}).join(
        t[[ent_key, "close", "prev_close"]].rename(columns={ent_key: "ent_ref"}), how="inner").dropna()
    x["sig"] = x["sig_px"] / x["sig_prev"] - 1
    x = x[x["ent_ref"] < x["prev_close"] * LIMIT_UP]
    x["gross"] = x["close"] / x["ent_ref"] - 1                  # 비용 전(중간가 기준) — 후보 간 공통 정의
    return x


def trade_table(snap_sig, snap_trd, dly_sig, dly_trd, sig_key, ent_key, direction, slip_ticks, fee=FEE):
    x = day_table(snap_sig, snap_trd, dly_sig, dly_trd, sig_key, ent_key)
    if direction == +1:
        x = x[x["sig"] > 0]
    elif direction == -1:
        x = x[x["sig"] < 0]
    x = x.copy()
    x["ent"] = x["ent_ref"] + slip_ticks * x["ent_ref"].map(tick)
    x["ext"] = x["close"]
    x["net"] = x["ext"] * (1 - fee - TAX_ETF) / (x["ent"] * (1 + fee)) - 1
    return x.reset_index()


# ── 통계 ──────────────────────────────────────────────────────────────

def boot(net, dates, n=10000, seed=0):
    s = pd.DataFrame({"d": dates, "x": net}).groupby("d")["x"].agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(s), (n, len(s)))
    bs = s["sum"].to_numpy()[k].sum(1) / s["size"].to_numpy()[k].sum(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5), (bs <= 0).mean()


def sim(x, init=INIT, div_tax=0.0, fee=FEE):
    """10만원, 정수 주, 하루 1회, 매번 전액. (최종, 매매 횟수, 평균 투자비율, MDD)"""
    cash, n, used, peak, mdd = float(init), 0, [], float(init), 0.0
    for _, r in x.sort_values("date").iterrows():
        q = int(cash // (r["ent"] * (1 + fee)))
        if q < 1:
            continue
        cost = q * r["ent"] * (1 + fee)
        pnl = q * r["ext"] * (1 - fee) - cost
        if div_tax and pnl > 0:
            pnl *= (1 - div_tax)
        used.append(cost / cash)
        cash += pnl
        n += 1
        peak = max(peak, cash)
        mdd = min(mdd, cash / peak - 1)
    return round(cash), n, (np.mean(used) if used else np.nan), mdd


def summarize(name, tier, x, div_tax=0.0, fee=FEE):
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
    fin, nt, used, mdd = sim(x, div_tax=div_tax, fee=fee)
    row.update({
        "days": len(ud), "first": str(pd.Timestamp(ud[0]).date()), "last": str(pd.Timestamp(ud[-1]).date()),
        "win_rate": (net > 0).mean(), "gross_mean_%": x["gross"].mean() * 100, "net_mean_%": net.mean() * 100,
        "net_sd_%": net.std() * 100, "ci_lo_%": lo * 100, "ci_hi_%": hi * 100, "p_le0": p0,
        "h1_%": net[dates < cut].mean() * 100, "h2_%": net[dates >= cut].mean() * 100,
        "t_stat": net.mean() / (net.std(ddof=1) / np.sqrt(len(net))),
        "sim_final": fin, "sim_trades": nt, "sim_invested": used, "sim_mdd_%": mdd * 100,
    })
    row["pass"] = bool(row["net_mean_%"] > 0 and p0 < ALPHA and row["h1_%"] > 0 and row["h2_%"] > 0 and fin > INIT)
    return row


def decompose(allday, n=10000, seed=1):
    """(후보 2) 신호 양(+)일과 음(-)일의 비용 전 수익 차이, 일자 부트스트랩 구간, 상관. (후보 3) 5분위."""
    up, dn = allday[allday["sig"] > 0]["gross"].to_numpy(), allday[allday["sig"] <= 0]["gross"].to_numpy()
    rng = np.random.default_rng(seed)
    d = [rng.choice(up, len(up)).mean() - rng.choice(dn, len(dn)).mean() for _ in range(n)]
    q = pd.qcut(allday["sig"], 5, labels=False, duplicates="drop")
    return {"n_up": len(up), "n_dn": len(dn), "gross_up_%": up.mean() * 100, "gross_dn_%": dn.mean() * 100,
            "diff_%": (up.mean() - dn.mean()) * 100, "diff_lo_%": np.percentile(d, 2.5) * 100,
            "diff_hi_%": np.percentile(d, 97.5) * 100, "corr": np.corrcoef(allday["sig"], allday["gross"])[0, 1],
            "quintiles_%": "/".join(f"{v*100:+.3f}" for v in allday.groupby(q)["gross"].mean())}


# ── 합성 검증 ─────────────────────────────────────────────────────────

def selftest():
    d0, d1 = pd.Timestamp("2030-01-02"), pd.Timestamp("2030-01-03")
    rows = []
    for d, o9, c9, o14 in ((d0, 10000, 9900, 9950), (d1, 10000, 10100, 10200)):
        for h in range(9, 15):
            o = {9: o9, 14: o14}.get(h, c9)
            c = {9: c9, 14: o14 + 50}.get(h, o)
            rows.append({"dt": d + pd.Timedelta(hours=h), "open": o, "close": c})
    bars = pd.DataFrame(rows)
    dly = pd.DataFrame({"open": [10000, 10000], "close": [10000, 10300]}, index=[d0, d1])
    dly["prev_close"] = [np.nan, 10000]
    snap = snapshots(bars, 60)
    assert snap.loc[d1, "px10"] == 10100 and snap.loc[d1, "open1400"] == 10200, snap
    assert snap.loc[d1, "px1500"] == 10250 and snap.loc[d1, "px14"] == 10100, snap     # 14:00봉 종가 = 15:00 가격
    x = trade_table(snap, snap, dly, dly, "10", "open1400", +1, 0.5)
    assert len(x) == 1
    assert abs(x["net"].iloc[0] - (10300 * (1 - FEE) / ((10200 + 2.5) * (1 + FEE)) - 1)) < 1e-12
    dly2 = dly.copy(); dly2["prev_close"] = [np.nan, 10200]
    assert len(trade_table(snap, snap, dly2, dly2, "10", "open1400", +1, 0.5)) == 0
    assert len(trade_table(snap, snap, dly2, dly2, "10", "open1400", -1, 0.5)) == 1
    dly3 = dly.copy(); dly3["prev_close"] = [np.nan, 7800]
    assert len(trade_table(snap, snap, dly3, dly3, "10", "open1400", +1, 0.5)) == 0
    dly4 = dly.copy(); dly4.loc[d1, "open"] = 10100
    assert len(trade_table(snap, snap, dly4, dly4, "10", "open1400", +1, 0.5)) == 0
    r5 = [{"dt": d1 + pd.Timedelta(hours=9, minutes=m), "open": 100 + m, "close": 100 + m + 1} for m in range(0, 390, 5)]
    s5 = snapshots(pd.DataFrame(r5), 5)
    assert s5.loc[d1, "px10"] == 156 and s5.loc[d1, "px0930"] == 126 and s5.loc[d1, "px1500"] == 100 + 355 + 1
    assert s5.loc[d1, "open1400"] == 400 and s5.loc[d1, "open1455"] == 455
    # (후보 3 이식) 룩어헤드 교란: 신호 시각 이후 봉을 마구 바꿔도 px10은 그대로여야 한다
    r5b = pd.DataFrame(r5)
    late = r5b["dt"] >= d1 + pd.Timedelta(hours=10)
    r5b.loc[late, ["open", "close"]] = r5b.loc[late, ["open", "close"]] * 7 + 13
    s5b = snapshots(r5b, 5)
    assert s5b.loc[d1, "px10"] == s5.loc[d1, "px10"] and s5b.loc[d1, "px0930"] == s5.loc[d1, "px0930"]
    assert tick(1999) == 1 and tick(2000) == 5
    xs = pd.DataFrame({"date": [d1], "ent": [30000.0], "ext": [30300.0]})
    fin, n, _, _ = sim(xs)
    assert n == 1 and fin == round(INIT + 3 * 30300 * (1 - FEE) - 3 * 30000 * (1 + FEE))
    print("selftest OK (12 checks)")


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
    tiers = {t: load_tier(t) for t in ("60m", "5m", "1m")}
    rows, trades = [], []
    for tier, snaps in tiers.items():
        for name, trd, sg, sk, ek, dr in VARIANTS:
            if tier == "60m" and ek == "open1455":
                continue
            for sl in (0.0, 0.5, 1.0, 2.0):
                x = trade_table(snaps[sg], snaps[trd], dly[sg], dly[trd], sk, ek, dr, sl)
                r = summarize(name, tier, x)
                r["slip_ticks"] = sl
                rows.append(r)
                if sl == SLIP_TICKS:
                    trades.append(x.assign(tier=tier, variant=name))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "summary_all.csv"), index=False, encoding="utf-8-sig")
    tr = pd.concat(trades, ignore_index=True)
    tr.to_csv(os.path.join(OUT, "trades.csv"), index=False, encoding="utf-8-sig")
    base = res[res["slip_ticks"] == SLIP_TICKS]
    cols = ["tier", "variant", "n", "win_rate", "gross_mean_%", "net_mean_%", "ci_lo_%", "ci_hi_%", "p_le0",
            "h1_%", "h2_%", "sim_final", "sim_mdd_%", "pass"]
    pd.set_option("display.width", 250)
    print(base[cols].round(4).to_string(index=False))
    base[cols].to_csv(os.path.join(OUT, "summary.csv"), index=False, encoding="utf-8-sig")

    # (후보 2·3 이식) 신호가 무엇을 더하는가 — 60분봉 전 기간, 모든 날
    dec = []
    s60 = tiers["60m"]
    for label, trd, sk, ek in (("200TR 10시 신호 → 14:00~종가", "278530", "10", "open1400"),
                               ("200TR 10시 신호 → 15:00~종가", "278530", "10", "px1500"),
                               ("코스닥150 10시 신호 → 14:00~종가", "229200", "10", "open1400"),
                               ("코스닥150 14시 신호 → 15:00~종가", "229200", "14", "px1500")):
        dec.append({"what": label, **decompose(day_table(s60[trd], s60[trd], dly[trd], dly[trd], sk, ek))})
    dec = pd.DataFrame(dec)
    dec.to_csv(os.path.join(OUT, "decomposition.csv"), index=False, encoding="utf-8-sig")
    print(dec.round(4).to_string(index=False))

    # (후보 3 이식, 사후 참고) 수수료 민감도 — 주 설계 P
    fee_rows = []
    for fee in (0.00015, 0.00005, 0.000036, 0.0):
        x = trade_table(s60["278530"], s60["278530"], dly["278530"], dly["278530"], "10", "open1400", +1, 0.5, fee=fee)
        r = summarize("P", "60m", x, fee=fee)
        fee_rows.append({"fee_one_way_%": fee * 100, "net_mean_%": r["net_mean_%"], "p_le0": r["p_le0"],
                         "sim_final": r["sim_final"]})
    fee_df = pd.DataFrame(fee_rows)
    fee_df.to_csv(os.path.join(OUT, "fee_sensitivity.csv"), index=False)
    print(fee_df.round(4).to_string(index=False))

    # (후보 2 이식) 장기 기준선: 매일 시가 단일가 매수 → 종가 단일가 매도 (일봉 10년, 스프레드 0, 수수료만)
    lt = []
    for c in ("278530", "229200"):
        d = dly[c].dropna().copy()
        d["net"] = d["close"] * (1 - FEE) / (d["open"] * (1 + FEE)) - 1
        d["gross"] = d["close"] / d["open"] - 1
        lo, hi, p0 = boot(d["net"].to_numpy(), d.index.to_numpy())
        lt.append({"code": c, "first": str(d.index[0].date()), "last": str(d.index[-1].date()), "n": len(d),
                   "gross_mean_%": d["gross"].mean() * 100, "net_mean_%": d["net"].mean() * 100,
                   "ci_lo_%": lo * 100, "ci_hi_%": hi * 100, "p_le0": p0})
    lt = pd.DataFrame(lt)
    lt.to_csv(os.path.join(OUT, "longrun_open_to_close.csv"), index=False)
    print(lt.round(4).to_string(index=False))

    # 60분봉 연도별 (P, V1, G1, G3)
    yr = []
    for name in tr["variant"].unique():
        x = tr[(tr["tier"] == "60m") & (tr["variant"] == name)]
        for y, g in x.groupby(pd.to_datetime(x["date"]).dt.year):
            yr.append({"variant": name, "year": y, "n": len(g), "net_mean_%": g["net"].mean() * 100,
                       "gross_mean_%": g["gross"].mean() * 100})
    pd.DataFrame(yr).to_csv(os.path.join(OUT, "by_year_60m.csv"), index=False, encoding="utf-8-sig")
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
