# -*- coding: utf-8 -*-
"""Arena 2 후보 2 — 개별주 분봉 '시장 폭(breadth)' 집계 → 거래세 없는 지수 ETF 오후 롱/쉼 스캘핑

질문 (BRIEF 보완점 2·4): 개별주 분봉 신호는 상대 정보뿐이었다(추격 t -6~-10, VWAP 역추세 상대 +0.29%).
그 정보를 **시장 수준으로 집계**하면 지수 ETF의 **절대** 방향을 알려 주는가? 음(-)의 정보는 '안 사는 날'로 쓴다.

설계 (한 가지 틀, 결과를 보기 전에 고정)
  결정 시각 T = 14:00. 특징은 '봉 종료 시각 ≤ 14:00'인 5분봉만 쓴다(Yahoo 5분봉 = 봉 시작 시각 → 13:55봉까지).
  대상 종목 = 그날 매매가능 전 종목(run_youtube.universe_all: D-1 기준 종가≥1000, 거래대금≥10억, 20일 평균≥3억)
            중 일봉 시가와 분봉 첫 시가가 0.2% 안에서 맞는 종목(수정주가 불일치 제외).
  특징 5개 (전부 T 시점 횡단면):
    B1 상승 비율     : px@T > 전일 KRX 종가 인 종목 비율
    B2 VWAP 이탈 비율: close@T ≤ 당일 VWAP@T × 0.97 인 종목 비율 (R1 신호의 상태판)
    B3 추격 비율     : 13:00~14:00(봉 종료 기준)에 M1(3연속 양봉·봉 +1%) 또는 M2(당일 신고가 돌파·시가 대비 +3%)가
                       한 번이라도 뜬 종목 비율 (COMBO 진단과 같은 정의, 5분봉 R=5)
    B4 분산         : 전일 종가 대비 수익률(±30% 절단)의 횡단면 표준편차
    B5 거래대금 집중 : 09:00~T 누적 거래대금 상위 20종목 몫
  상품 = KODEX 200TR(278530, 특징은 KOSPI 종목) / KODEX 코스닥150(229200, 특징은 KOSDAQ 종목).
  체결 = ETF 5분봉 14:00봉 시가 + 0.5틱 매수(신호 확인 봉의 다음 봉) → 당일 종가 단일가(Yahoo 일봉 종가, 스프레드 0) 매도.
  비용 = 수수료 편도 0.015%, 거래세 0(ETF), 호가 2,000원 미만 1원·이상 5원.

규칙 두 종류 (모두 사전 등록)
  S 계열 (설계/검증 분할, 판정용) — 59거래일을 시간순으로 앞 29일(설계) / 뒤 30일(검증).
     설계 구간에서만: 특징 f와 비용 전 수익(14:00→종가)의 상관 부호 s, 문턱 = 설계 구간 f의 중앙값.
     검증 구간: s·(f − 문턱) > 0 인 날만 매수(나머지 날은 '안 사는 날').
     S1~S5 = B1~B5 단독, SC = 합성점수 Σ s_i·z_i (z는 설계 구간 평균·표준편차), 문턱 = 설계 구간 점수 중앙값.
     두 상품 × 6 = 12개.
  Q 계열 (사전 부호, 확장 중앙값, 전 기간) — 부호를 과거 연구에서 미리 정하고 문턱은 '그날 이전 날들'의 중앙값
     (앞 10일 준비 기간 제외). 판정은 하지 않고 검증 보조용.
     Q1 278530: B3 추격 비율 > 과거 중앙값이면 안 산다 (추격 = 음의 정보, COMBO §1)
     Q2 229200: B2 VWAP 이탈 비율 > 과거 중앙값이면 산다 (시장 수준 되돌림; 코스닥150 장중 상관 -0.17, ARENA §3.2)
  주 설계 P = SC-278530 (합성, 200TR — 반 틱 비용이 가장 작다). 판정은 P 하나. 나머지는 해석용.
  대조군 = 같은 구간 매일 14:00 매수(같은 상품·같은 시각). 비교는 거래 단위.
  α = 0.05 / 14 (변형 14개 본페로니).
  합격 = 검증 구간 회당 순 > 0 AND 일자 부트스트랩 P(≤0) < α AND 검증 구간 전반·후반 모두 양수 AND 10만원 시뮬 > 10만원.

검정력(사전 추정 σ≈0.5~0.9%였으나 실측 σ=1.17%): 검증 29일 중 약 15회 → 표준오차 ≈ 0.30%.
         α=0.0036 단측에서 80% 검정력 최소 효과 ≈ 3.5×SE ≈ 1.0%/회. 합리적 엣지(0.05%)는 원천적으로 못 잡는다.
출력: results/arena2/cand_2/*.csv
"""
import os, sys, glob, time
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "results", "arena2", "cand_2")
os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
ETF_DIR = os.path.join(ROOT, "results", "arena", "final", "data")
PANEL = os.path.join(ROOT, "data", "raw", "hourly", "bars_5m_all.parquet")
MIN_DIR = os.path.join(ROOT, "data", "raw", "minute")

# ── 고정 파라미터 ─────────────────────────────────────────────────────
T_HM = 1400                 # 결정 시각
CHASE_FROM = 1300           # 추격 신호 창 (봉 종료 시각 기준 (13:00, 14:00])
VWAP_DEV = 0.97
TOPN = 20
RET_CLIP = 0.30
LAST_DAY = pd.Timestamp("2026-09-29")
N_DESIGN = 29               # 앞 29일 설계, 뒤 30일 검증
WARMUP = 10                 # Q 계열 확장 중앙값 준비일
FEE, TAX = 0.00015, 0.0
SLIP_TICKS = 0.5
MISMATCH = 0.002
LIMIT_UP = 1.295
INIT = 100_000
N_VARIANTS = 14
MIN_N = 10                  # [사후 보정] 첫 실행에서 SC-278530이 검증 2회로 기계적 '합격'(2일 부트스트랩 P=0)이 나왔다.
                            # 2~3회는 부트스트랩이 의미가 없으므로 합격에 최소 10회를 요구한다. pass_raw는 원래 기준.
ALPHA = 0.05 / N_VARIANTS
FEATS = ["B1_adv", "B2_vwapdev", "B3_chase", "B4_disp", "B5_conc"]
ETFS = {"278530": "KOSPI", "229200": "KOSDAQ"}
MAIN = ("SC", "278530")
Q_RULES = [("Q1 추격비율 높으면 쉼", "278530", "B3_chase", -1),
           ("Q2 VWAP이탈 많으면 매수", "229200", "B2_vwapdev", +1)]


def tick(p):
    return 1.0 if p < 2000 else 5.0


# ── 시장 폭 특징 ──────────────────────────────────────────────────────

def breadth(m, t_hm=T_HM):
    """m: 5분봉(dt=봉 시작) + p_close(전일 KRX 종가) + market. 봉 종료 ≤ T만 사용.
    반환: (date, market)별 특징. m은 (code, dt) 정렬, 같은 날 여러 시장 가능."""
    m = m.copy()
    m["hm"] = m["dt"].dt.hour * 100 + m["dt"].dt.minute
    end = m["dt"] + pd.Timedelta(minutes=5)
    end_hm = end.dt.hour * 100 + end.dt.minute
    m = m[end_hm <= t_hm].sort_values(["code", "dt"]).reset_index(drop=True)
    end_hm = (m["dt"] + pd.Timedelta(minutes=5)).dt.hour * 100 + (m["dt"] + pd.Timedelta(minutes=5)).dt.minute
    g = [m["code"], m["date"]]
    tp = (m["high"] + m["low"] + m["close"]) / 3
    cv = m.groupby(g)["volume"].cumsum()
    m["vwap"] = ((tp * m["volume"]).groupby(g).cumsum() / cv.replace(0, np.nan)).fillna(m["close"])
    gg = m.groupby(g, sort=False)
    m["o0"] = gg["open"].transform("first")
    m["close_p"] = gg["close"].shift(1)
    m["hod_prev"] = gg["high"].transform(lambda s: s.cummax().shift(1))
    bull = (m["close"] > m["open"]).astype(int)
    m["bull3"] = bull.groupby(g).transform(lambda s: s.rolling(3, min_periods=3).sum()) == 3
    m1 = (m["hm"] >= 915) & m["bull3"] & (m["close"] / m["close_p"] - 1 >= 0.01)
    m2 = (m["hm"] >= 930) & (m["close"] > m["hod_prev"]) & (m["close"] / m["o0"] - 1 >= 0.03)
    m["chase"] = (m1 | m2) & (end_hm > CHASE_FROM)
    m["val"] = m["close"] * m["volume"]
    last = gg.tail(1).set_index(["code", "date"])
    # 마지막 봉이 T에 끝나지 않는 종목일(거래 없음·결측)은 제외
    last_end = (last["dt"] + pd.Timedelta(minutes=5))
    last = last[(last_end.dt.hour * 100 + last_end.dt.minute) == t_hm]
    agg = m.groupby(["code", "date"]).agg(chase=("chase", "any"), cumval=("val", "sum"))
    x = last[["close", "vwap", "p_close", "market"]].join(agg, how="inner").reset_index()
    x["ret"] = (x["close"] / x["p_close"] - 1).clip(-RET_CLIP, RET_CLIP)

    def f(d):
        v = d["cumval"].sort_values(ascending=False)
        return pd.Series({"n_stocks": len(d),
                          "B1_adv": (d["close"] > d["p_close"]).mean(),
                          "B2_vwapdev": (d["close"] <= d["vwap"] * VWAP_DEV).mean(),
                          "B3_chase": d["chase"].mean(),
                          "B4_disp": d["ret"].std(),
                          "B5_conc": v.iloc[:TOPN].sum() / v.sum() if v.sum() > 0 else np.nan})
    return x.groupby(["date", "market"])[list(x.columns.drop(["date", "market"]))].apply(f).reset_index()


# ── 데이터 ────────────────────────────────────────────────────────────

def load_panel():
    from run_youtube import daily_long, universe_all
    b = pd.read_parquet(PANEL)
    b["dt"] = b["dt"].dt.tz_localize(None)
    b["date"] = b["dt"].dt.normalize()
    b = b[b["date"] <= LAST_DAY]
    hm = b["dt"].dt.hour * 100 + b["dt"].dt.minute
    b = b[(hm >= 900) & (hm < T_HM)]
    days = np.sort(b["date"].unique())
    uni = universe_all(daily_long(), days)[["date", "code", "p_close", "d_open"]]
    mk = pd.read_csv(os.path.join(ROOT, "data", "interim", "universe.csv"), dtype=str)
    mk = mk.rename(columns={"itemCode": "code"})[["code", "market"]]
    b = b.merge(uni, on=["date", "code"], how="inner").merge(mk, on="code", how="inner")
    o_first = b.sort_values("dt").groupby(["code", "date"])["open"].transform("first")
    b = b[(b["d_open"] / o_first.reindex(b.index) - 1).abs() <= MISMATCH]
    return b.sort_values(["code", "dt"]).reset_index(drop=True), days


def etf_days(code):
    """ETF 일별: 14:00봉 시가(진입 기준), KRX 종가, 전일 종가. 첫 봉 09:00·기준 일치·상한가 필터."""
    e = pd.read_parquet(os.path.join(ETF_DIR, f"{code}_5m.parquet"))
    e["date"] = e["dt"].dt.normalize()
    e["hm"] = e["dt"].dt.hour * 100 + e["dt"].dt.minute
    e = e[(e["hm"] >= 900) & (e["hm"] < 1520)].sort_values("dt")
    rows = []
    for d, g in e.groupby("date"):
        if g["hm"].iloc[0] != 900:
            continue
        o = g[g["hm"] == T_HM]
        rows.append({"date": d, "first_open": g["open"].iloc[0], "ent_ref": o["open"].iloc[0] if len(o) else np.nan})
    s = pd.DataFrame(rows).set_index("date")
    d = pd.read_parquet(os.path.join(ETF_DIR, f"{code}_1d.parquet"))
    d["date"] = d["dt"].dt.normalize()
    d = d.drop_duplicates("date", keep="last").sort_values("date").set_index("date")
    d["prev_close"] = d["close"].shift(1)
    x = s.join(d[["open", "close", "prev_close"]], how="inner")
    x = x[(x["first_open"] / x["open"] - 1).abs() <= MISMATCH]
    x = x[x["ent_ref"] < x["prev_close"] * LIMIT_UP].dropna()
    x["gross"] = x["close"] / x["ent_ref"] - 1
    x["ent"] = x["ent_ref"] + SLIP_TICKS * x["ent_ref"].map(tick)
    x["ext"] = x["close"]
    x["net"] = x["ext"] * (1 - FEE - TAX) / (x["ent"] * (1 + FEE)) - 1
    return x[x.index <= LAST_DAY]


# ── 규칙 ──────────────────────────────────────────────────────────────

def fit_design(tab, feats):
    """설계 구간 tab에서 부호·문턱·z 파라미터를 추정. tab: feats + gross."""
    p = {}
    for f in feats:
        c = np.corrcoef(tab[f], tab["gross"])[0, 1]
        p[f] = {"sign": 1.0 if c >= 0 else -1.0, "corr": c, "thr": tab[f].median(),
                "mu": tab[f].mean(), "sd": tab[f].std()}
    sc = sum(p[f]["sign"] * (tab[f] - p[f]["mu"]) / p[f]["sd"] for f in feats)
    p["SC"] = {"sign": 1.0, "thr": sc.median(), "corr": np.corrcoef(sc, tab["gross"])[0, 1]}
    return p


def score(tab, p, f, feats):
    if f == "SC":
        return sum(p[k]["sign"] * (tab[k] - p[k]["mu"]) / p[k]["sd"] for k in feats)
    return p[f]["sign"] * (tab[f] - p[f]["thr"])


def take(tab, p, f, feats):
    s = score(tab, p, f, feats)
    thr = p["SC"]["thr"] if f == "SC" else 0.0
    return s > thr


def expanding_rule(tab, f, sign, warm=WARMUP):
    """그날 이전 날들만의 중앙값을 문턱으로. sign=+1: f > 중앙값이면 매수, -1: f > 중앙값이면 쉼."""
    v = tab[f].to_numpy()
    out = np.zeros(len(v), dtype=bool)
    for i in range(len(v)):
        if i < warm:
            continue
        med = np.median(v[:i])
        out[i] = (v[i] > med) if sign > 0 else (v[i] <= med)
    return out


# ── 통계 ──────────────────────────────────────────────────────────────

def boot(net, dates, n=10000, seed=0):
    s = pd.DataFrame({"d": dates, "x": net}).groupby("d")["x"].agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(s), (n, len(s)))
    bs = s["sum"].to_numpy()[k].sum(1) / s["size"].to_numpy()[k].sum(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5), (bs <= 0).mean()


def sim(x, init=INIT, fee=FEE):
    cash, n, used, peak, mdd = float(init), 0, [], float(init), 0.0
    for _, r in x.sort_index().iterrows():
        q = int(cash // (r["ent"] * (1 + fee)))
        if q < 1:
            continue
        cost = q * r["ent"] * (1 + fee)
        used.append(cost / cash)
        cash += q * r["ext"] * (1 - fee - TAX) - cost
        n += 1
        peak = max(peak, cash)
        mdd = min(mdd, cash / peak - 1)
    return round(cash), n, (np.mean(used) if used else np.nan), mdd


def summarize(name, code, seg, x, base=None):
    row = {"variant": name, "etf": code, "segment": seg, "n": len(x)}
    if len(x) < 2:
        return row
    net = x["net"].to_numpy()
    dates = x.index.to_numpy()
    lo, hi, p0 = boot(net, dates)
    ud = np.sort(np.unique(dates))
    cut = ud[len(ud) // 2]
    fin, nt, used, mdd = sim(x)
    row.update({"days": len(ud), "first": str(pd.Timestamp(ud[0]).date()), "last": str(pd.Timestamp(ud[-1]).date()),
                "win_rate": (net > 0).mean(), "gross_mean_%": x["gross"].mean() * 100, "net_mean_%": net.mean() * 100,
                "net_sd_%": net.std(ddof=1) * 100, "ci_lo_%": lo * 100, "ci_hi_%": hi * 100, "p_le0": p0,
                "h1_%": net[dates < cut].mean() * 100, "h2_%": net[dates >= cut].mean() * 100,
                "sim_final": fin, "sim_trades": nt, "sim_invested": used, "sim_mdd_%": mdd * 100})
    if base is not None:
        # 같은 구간·같은 시각 매일 매수 대조군 대비 (거래 단위: 산 날 평균 − 안 산 날 평균, 일자 부트스트랩)
        skip = base.loc[~base.index.isin(x.index), "gross"].to_numpy()
        take_ = x["gross"].to_numpy()
        row["base_net_%"] = base["net"].mean() * 100
        row["take_minus_skip_%"] = (take_.mean() - skip.mean()) * 100 if len(skip) else np.nan
        if len(skip) >= 2:
            rng = np.random.default_rng(7)
            dd = [rng.choice(take_, len(take_)).mean() - rng.choice(skip, len(skip)).mean() for _ in range(5000)]
            row["tms_lo_%"], row["tms_hi_%"] = np.percentile(dd, 2.5) * 100, np.percentile(dd, 97.5) * 100
    row["pass_raw"] = bool(row["net_mean_%"] > 0 and p0 < ALPHA and row["h1_%"] > 0 and row["h2_%"] > 0 and fin > INIT)
    row["pass"] = row["pass_raw"] and len(x) >= MIN_N
    return row


# ── 합성 검증 ─────────────────────────────────────────────────────────

def synth_panel(seed=0, ndays=2, nst=6):
    rng = np.random.default_rng(seed)
    rows = []
    for di in range(ndays):
        d = pd.Timestamp("2030-01-02") + pd.Timedelta(days=di)
        for s in range(nst):
            px = 10000.0
            for k in range(0, 75):   # 09:00 ~ 15:10
                t = d + pd.Timedelta(hours=9, minutes=5 * k)
                o = px
                c = px * (1 + rng.normal(0, 0.004))
                rows.append({"dt": t, "date": d, "code": f"{s:06d}", "open": o, "high": max(o, c) * 1.001,
                             "low": min(o, c) * 0.999, "close": c, "volume": int(rng.integers(100, 1000)),
                             "p_close": 10000.0, "market": "KOSPI" if s % 2 else "KOSDAQ"})
                px = c
    return pd.DataFrame(rows)


def selftest():
    n = 0
    # 1) 결정론적 특징: 알려진 값
    d = pd.Timestamp("2030-01-02")
    rows = []
    for s, (pc, path) in enumerate([(100, [100, 101, 102, 103]), (100, [100, 99, 98, 90]), (100, [100, 100, 100, 100])]):
        for k in range(60):   # 09:00~13:55
            p = path[min(k // 15, 3)]
            rows.append({"dt": d + pd.Timedelta(hours=9, minutes=5 * k), "date": d, "code": f"{s:06d}",
                         "open": p, "high": p, "low": p, "close": p, "volume": 100, "p_close": pc, "market": "KOSPI"})
    f = breadth(pd.DataFrame(rows)).iloc[0]
    assert f["n_stocks"] == 3 and abs(f["B1_adv"] - 1 / 3) < 1e-12, f; n += 1
    # 종목 2: VWAP ≈ (100·15+99·15+98·15+90·15)/60 = 96.75, 90 ≤ 0.97·96.75=93.8 → 이탈
    assert abs(f["B2_vwapdev"] - 1 / 3) < 1e-12, f; n += 1
    assert f["B3_chase"] == 0, f; n += 1   # 양봉 없음(open=close)
    # 2) 룩어헤드 교란: T 이후 봉을 마구 바꿔도 특징 불변 (합성 무작위 패널)
    sp = synth_panel()
    f0 = breadth(sp)
    sp2 = sp.copy()
    late = (sp2["dt"] + pd.Timedelta(minutes=5)).dt.hour * 100 + (sp2["dt"] + pd.Timedelta(minutes=5)).dt.minute > T_HM
    for c in ("open", "high", "low", "close"):
        sp2.loc[late, c] = sp2.loc[late, c] * 3 + 7
    sp2.loc[late, "volume"] = 10 ** 7
    f1 = breadth(sp2)
    assert np.allclose(f0[FEATS].to_numpy(), f1[FEATS].to_numpy(), equal_nan=True); n += 1
    # 3) 반대로 T 이전 마지막 봉(13:55)을 바꾸면 특징이 바뀌어야 한다(검사가 헛돌지 않음)
    sp3 = sp.copy()
    last = (sp3["dt"].dt.hour * 100 + sp3["dt"].dt.minute) == 1355
    sp3.loc[last, "close"] = sp3.loc[last, "close"] * 1.2
    assert not np.allclose(breadth(sp3)["B1_adv"].to_numpy(), f0["B1_adv"].to_numpy()); n += 1
    # 4) 추격 신호: 3연속 양봉 +1%/봉이 13:00 이후면 잡고, 12:00대면 안 잡는다
    for start_k, expect in ((49, 1.0), (30, 0.0)):   # k=49 → 13:05 시작
        rows = []
        p = 100.0
        for k in range(60):
            o = p
            c = p * 1.012 if start_k <= k < start_k + 3 else p
            rows.append({"dt": d + pd.Timedelta(hours=9, minutes=5 * k), "date": d, "code": "000001",
                         "open": o, "high": max(o, c), "low": min(o, c), "close": c, "volume": 100,
                         "p_close": 100.0, "market": "KOSPI"})
            p = c
        assert breadth(pd.DataFrame(rows)).iloc[0]["B3_chase"] == expect, start_k; n += 1
    # 5) 설계/검증: 설계에서 추정한 부호·문턱만 검증에 쓰인다(검증 수익을 바꿔도 규칙 불변)
    rng = np.random.default_rng(3)
    tab = pd.DataFrame({f: rng.normal(size=40) for f in FEATS})
    tab["gross"] = 0.01 * tab["B1_adv"] + rng.normal(0, 0.001, 40)
    p = fit_design(tab.iloc[:20], FEATS)
    assert p["B1_adv"]["sign"] == 1.0; n += 1
    t_a = take(tab.iloc[20:], p, "SC", FEATS)
    tab2 = tab.copy(); tab2.loc[20:, "gross"] = -tab2.loc[20:, "gross"] * 5
    t_b = take(tab2.iloc[20:], fit_design(tab2.iloc[:20], FEATS), "SC", FEATS)
    assert (t_a == t_b).all(); n += 1
    # 6) 확장 중앙값은 과거만: 미래 값을 바꿔도 앞 결정 불변
    r1 = expanding_rule(tab, "B1_adv", +1)
    tab3 = tab.copy(); tab3.loc[30:, "B1_adv"] = 99
    r2 = expanding_rule(tab3, "B1_adv", +1)
    assert (r1[:30] == r2[:30]).all() and r1[:WARMUP].sum() == 0; n += 1
    # 7) 비용·시뮬
    assert tick(1999) == 1 and tick(2000) == 5; n += 1
    x = pd.DataFrame({"ent": [40002.5], "ext": [40400.0], "net": [0.0], "gross": [0.0]}, index=[d])
    fin, k, _, _ = sim(x)
    assert k == 1 and fin == round(INIT + 2 * 40400 * (1 - FEE) - 2 * 40002.5 * (1 + FEE)); n += 1
    print(f"selftest OK ({n} checks)")


def realdata_lookahead(panel):
    """실데이터 교란: 3일을 골라 T 이후 봉(원래 없으므로 T 이전 마지막 봉 직후 가짜 봉을 추가)과
    다른 날 데이터를 바꿔도 해당 날 특징 불변."""
    ds = np.sort(panel["date"].unique())[[5, 30, 50]]
    sub = panel[panel["date"].isin(ds)].copy()
    f0 = breadth(sub).set_index(["date", "market"])[FEATS]
    fake = sub[(sub["dt"].dt.hour * 100 + sub["dt"].dt.minute) == 1355].copy()
    fake["dt"] = fake["dt"] + pd.Timedelta(minutes=5)
    for c in ("open", "high", "low", "close"):
        fake[c] = fake[c] * 0.5
    fake["volume"] = 10 ** 8
    sub2 = pd.concat([sub, fake]).sort_values(["code", "dt"]).reset_index(drop=True)
    f1 = breadth(sub2).set_index(["date", "market"])[FEATS]
    assert np.allclose(f0.to_numpy(), f1.loc[f0.index].to_numpy(), equal_nan=True)
    print("real-data lookahead perturbation OK")


# ── 1분봉 교차 확인 (특징 값의 해상도 일관성, 판정 무관) ────────────────

def minute_crosscheck(uni_pc, mk):
    fs = sorted(glob.glob(os.path.join(MIN_DIR, "*.parquet")))
    if not fs:
        return None
    rows = []
    for fp in fs:
        m = pd.read_parquet(fp)
        m["date"] = m["dt"].dt.normalize()
        hm = m["dt"].dt.hour * 100 + m["dt"].dt.minute
        m = m[(hm >= 900) & (hm < T_HM)]
        # 1분봉 → 5분봉 (1분 거래량은 5분 이상 합산해 쓴다)
        slot = ((m["dt"].dt.hour - 9) * 60 + m["dt"].dt.minute) // 5
        g = m.groupby([m["code"], m["date"], slot.rename("slot")])
        b = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                  volume=("volume", "sum")).reset_index()
        b["dt"] = b["date"] + pd.to_timedelta(9 * 60 + b["slot"] * 5, unit="m")
        rows.append(b.drop(columns="slot"))
    b = pd.concat(rows, ignore_index=True)
    b = b.merge(uni_pc, on=["date", "code"], how="inner").merge(mk, on="code", how="inner")
    return breadth(b.sort_values(["code", "dt"]).reset_index(drop=True))


# ── 실행 ──────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    selftest()
    panel, days = load_panel()
    print(f"panel {len(panel):,} rows, {panel['code'].nunique()} codes, {len(days)} days  ({time.time()-t0:.0f}s)")
    realdata_lookahead(panel)
    feat = breadth(panel)
    feat.to_csv(os.path.join(OUT, "breadth_features.csv"), index=False, encoding="utf-8-sig")
    print(f"features done ({time.time()-t0:.0f}s)")

    # 1분봉 교차 확인
    mk = panel[["code", "market"]].drop_duplicates()
    uni_pc = panel[["date", "code", "p_close"]].drop_duplicates()
    f1m = minute_crosscheck(uni_pc, mk)
    if f1m is not None:
        cc = f1m.merge(feat, on=["date", "market"], suffixes=("_1m", "_5m"))
        rows = [{"feature": f, "n": len(cc), "corr_1m_vs_5m": np.corrcoef(cc[f + "_1m"], cc[f + "_5m"])[0, 1],
                 "mean_1m": cc[f + "_1m"].mean(), "mean_5m": cc[f + "_5m"].mean()} for f in FEATS]
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "crosscheck_1m_5m.csv"), index=False)
        print(pd.DataFrame(rows).round(3).to_string(index=False))

    rows, trades, params, ic, drift, fullic, b3 = [], [], [], [], [], [], []
    for code, mkt in ETFS.items():
        e = etf_days(code)
        tab = feat[feat["market"] == mkt].set_index("date")[FEATS + ["n_stocks"]].join(e, how="inner").sort_index()
        tab = tab.dropna(subset=FEATS)
        des, val = tab.iloc[:N_DESIGN], tab.iloc[N_DESIGN:]
        p = fit_design(des, FEATS)
        for f in FEATS + ["SC"]:
            params.append({"etf": code, "feature": f, "design_corr": p[f]["corr"], "sign": p[f]["sign"],
                           "thr": p[f]["thr"]})
            # 해석용: 검증 구간 상관(부호가 유지되는가)
            s_val = score(val, p, f, FEATS)
            ic.append({"etf": code, "feature": f, "design_corr": p[f]["corr"],
                       "valid_corr_signed": np.corrcoef(s_val, val["gross"])[0, 1] * (1 if f == "SC" else 1),
                       "n_design": len(des), "n_valid": len(val)})
        # 대조군
        rows.append(summarize("대조군 매일 14:00", code, "valid", val))
        rows.append(summarize("대조군 매일 14:00", code, "all", tab))
        for f in FEATS + ["SC"]:
            name = f"S-{f}" if f != "SC" else "SC 합성"
            tk = take(val, p, f, FEATS)
            x = val[tk.to_numpy()]
            r = summarize(name, code, "valid", x, base=val)
            r["is_main"] = (f, code) == MAIN
            rows.append(r)
            trades.append(x.assign(variant=name, etf=code))
            # 해석용(판정 아님): 같은 규칙을 설계 구간에 적용 = 표본 내
            rows.append(summarize(name, code, "design(in-sample)", des[take(des, p, f, FEATS).to_numpy()], base=des))
        for qn, qc, qf, qs in Q_RULES:
            if qc != code:
                continue
            tk = expanding_rule(tab, qf, qs)
            elig = tab.iloc[WARMUP:]
            x = tab[tk]
            rows.append(summarize(qn, code, "all(expanding)", x, base=elig))
            rows.append(summarize("대조군 매일 14:00 (Q 구간)", code, "all(expanding)", elig))
            trades.append(x.assign(variant=qn, etf=code))
        # ── 사후 진단 (판정 아님, 결과를 본 뒤 추가) ─────────────────────────
        # (a) 특징 수준 이동: 설계 중앙값 문턱이 검증에서 몇 번 발동했는가의 원인
        for f in FEATS:
            drift.append({"etf": code, "feature": f, "design_mean": des[f].mean(), "valid_mean": val[f].mean(),
                          "design_sd": des[f].std(), "valid_sd": val[f].std(),
                          "valid_frac_above_design_median": (val[f] > p[f]["thr"]).mean()})
        # (b) 전 기간 상관(비용 전 14:00→종가)과 일자 부트스트랩 95% 구간
        rng = np.random.default_rng(11)
        for f in FEATS:
            v, g_ = tab[f].to_numpy(), tab["gross"].to_numpy()
            bs = []
            for _ in range(5000):
                k = rng.integers(0, len(v), len(v))
                bs.append(np.corrcoef(v[k], g_[k])[0, 1])
            fullic.append({"etf": code, "feature": f, "n": len(v), "corr_all": np.corrcoef(v, g_)[0, 1],
                           "ci_lo": np.nanpercentile(bs, 2.5), "ci_hi": np.nanpercentile(bs, 97.5),
                           "corr_design": np.corrcoef(des[f], des["gross"])[0, 1],
                           "corr_valid": np.corrcoef(val[f], val["gross"])[0, 1]})
        # (b2) B3 추격 비율의 전 기간 중앙값 분할(표본 내 기술통계)과 ETF 자체 14:00 수익 통제 편상관
        e5 = pd.read_parquet(os.path.join(ETF_DIR, f"{code}_5m.parquet"))
        e5["date"] = e5["dt"].dt.normalize()
        px = e5[(e5["dt"].dt.hour * 100 + e5["dt"].dt.minute) == 1355].set_index("date")["close"]
        r14 = px.reindex(tab.index) / tab["prev_close"] - 1
        ok = r14.notna()
        A = np.column_stack([np.ones(ok.sum()), r14[ok]])
        res_b = tab.loc[ok, "B3_chase"] - A @ np.linalg.lstsq(A, tab.loc[ok, "B3_chase"], rcond=None)[0]
        res_g = tab.loc[ok, "gross"] - A @ np.linalg.lstsq(A, tab.loc[ok, "gross"], rcond=None)[0]
        hi = tab["B3_chase"] > tab["B3_chase"].median()
        b3.append({"etf": code, "n": len(tab), "gross_hi_%": tab.loc[hi, "gross"].mean() * 100,
                   "gross_lo_%": tab.loc[~hi, "gross"].mean() * 100, "net_hi_%": tab.loc[hi, "net"].mean() * 100,
                   "net_lo_%": tab.loc[~hi, "net"].mean() * 100, "corr_B3_r14": np.corrcoef(tab.loc[ok, "B3_chase"], r14[ok])[0, 1],
                   "corr_r14_gross": np.corrcoef(r14[ok], tab.loc[ok, "gross"])[0, 1],
                   "partial_corr_B3_gross|r14": np.corrcoef(res_b, res_g)[0, 1], "gross_sd_%": tab["gross"].std() * 100})
        # (c) 순위형 문턱: 설계 부호는 그대로, 문턱만 '그날 이전 모든 날'의 중앙값(수준 이동 제거). 검증 구간만.
        for f in ("B3_chase", "SC"):
            sc_all = score(tab, p, f, FEATS) if f == "SC" else p[f]["sign"] * tab[f]
            tk = np.array([i >= N_DESIGN and sc_all.iloc[i] > np.median(sc_all.iloc[:i]) for i in range(len(tab))])
            x = tab[tk]
            nm = f"H 사후 {f} 부호=설계, 문턱=확장중앙값"
            r = summarize(nm, code, "valid(post-hoc)", x, base=val)
            rows.append(r)
            trades.append(x.assign(variant=nm, etf=code))
        tab.reset_index().to_csv(os.path.join(OUT, f"daytable_{code}.csv"), index=False, encoding="utf-8-sig")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "summary.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(params).to_csv(os.path.join(OUT, "design_params.csv"), index=False)
    pd.DataFrame(ic).to_csv(os.path.join(OUT, "feature_ic.csv"), index=False)
    pd.DataFrame(drift).to_csv(os.path.join(OUT, "posthoc_feature_drift.csv"), index=False)
    pd.DataFrame(fullic).to_csv(os.path.join(OUT, "posthoc_feature_corr_all.csv"), index=False)
    print(pd.DataFrame(drift).round(4).to_string(index=False))
    print(pd.DataFrame(fullic).round(3).to_string(index=False))
    pd.DataFrame(b3).to_csv(os.path.join(OUT, "posthoc_b3_split.csv"), index=False)
    print(pd.DataFrame(b3).round(3).to_string(index=False))
    pd.concat(trades).reset_index().rename(columns={"index": "date"}).to_csv(
        os.path.join(OUT, "trades.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 260)
    cols = ["variant", "etf", "segment", "n", "win_rate", "gross_mean_%", "net_mean_%", "ci_lo_%", "ci_hi_%",
            "p_le0", "h1_%", "h2_%", "sim_final", "sim_mdd_%", "take_minus_skip_%", "tms_lo_%", "tms_hi_%", "pass_raw", "pass"]
    print(res[[c for c in cols if c in res]].round(4).to_string(index=False))
    print(pd.DataFrame(params).round(4).to_string(index=False))
    print(pd.DataFrame(ic).round(3).to_string(index=False))
    print(f"alpha={ALPHA:.5f}  done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
