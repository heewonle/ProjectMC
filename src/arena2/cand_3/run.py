# -*- coding: utf-8 -*-
"""Arena 2 · 후보 3 — 공시 직후 즉시 반응 이벤트 스캘핑 (개별주, 롱 온리, 당일 청산).

질문: KIND 공시(분 단위 접수시각)가 장중에 뜬 직후 수 분~수십 분의 반응을,
      공시 분 '다음' 봉 시가에 사서 잡을 수 있는가. 비용(≈0.35% 왕복) 후 절대 수익으로.

──────────────────────────────────────────────────────────────────────────
사전 고정 (결과를 보기 전에 박았다. 아래 값은 이후 바꾸지 않았다)
──────────────────────────────────────────────────────────────────────────
공시 선별
  - 장중 접수: 09:00 <= 접수시각 < 14:30  (14:30 이후는 반응을 볼 시간이 없다)
  - 원공시만: 제목에 '정정' 이 들어간 것 제외, 같은 접수번호 중복 제거
  - 자회사 공시 제외(모회사 가치 영향 희석)
  - 한 종목·하루 1건 = 그날 첫 적격 공시
  - '호재형' 유형(GOOD) — 제목 정확 일치:
      단일판매ㆍ공급계약체결 / (자율공시)            ← 수주
      자기주식취득결정 / 자기주식취득신탁계약체결결정 ← 자사주 매입
      주식소각결정 / 무상증자결정                     ← 주주환원·무상증자
      특허권취득(자율공시)... / 투자판단관련주요경영사항(특허권취득) / 기타경영사항(자율공시)(...특허권취득...)
    실적(공정공시)은 좋은지 나쁜지 제목으로 알 수 없어 뺐다.
체결
  - 시장이 공시를 보는 시각 = 접수 '분'. 진입 = 시작 시각이 (접수분 + 1분) 이상인 첫 봉의 시가.
    (접수분이 속한 봉은 절대 쓰지 않는다. 10:05 접수 → 10:10 봉, 10:04 접수 → 10:05 봉)
  - 매수가 = 진입봉 시가 + 0.5틱, 매도가 = 청산봉 시가 - 0.5틱 (연속매매 스프레드 반)
  - 청산 = 진입봉 시작 + H분에 시작하는 봉의 시가. 그 봉이 15:00 이후면 KRX 종가 단일가(스프레드 0)
  - 비용 = 수수료 0.015% x 2 + 거래세 0.20% (2026)
  - 진입 불가: 진입봉이 없거나 거래량 0(정지·무체결), 진입봉 시가 >= 상한가(잠김),
               일봉 시가와 첫 분봉 시가가 0.2% 넘게 다른 종목일(수정주가 기준 불일치)
  - 유니버스(전일 기준): 전일 종가 >= 1,000원, 전일 거래대금 >= 10억, 20일 평균 >= 3억
변형 (본 검정 6개 → 본페로니 α = 0.05/6)
  P   GOOD, H = 30분                    ← 주 판정
  V1  GOOD, H = 10분
  V2  GOOD, H = 60분
  V3  GOOD, 종가 단일가까지
  V4  공급계약만, H = 30분
  V5  GOOD + 공시봉 반응 >= +2% (공시가 든 봉 종가 / 그 앞 봉 종가), H = 30분  ← 반응 확인 추격
판정 (P 기준): 회당 순 > 0, 일자 부트스트랩 P(<=0) < 0.05/6, 전반·후반 모두 양수, 10만원 시뮬 > 10만원
추가 (정보용, 판정 아님)
  D   데이터로 고른 유형: 5분봉 앞 절반(설계)에서 H=30분 순수익 1위 제목(건수>=20) → 뒤 절반(검증)에서만 평가
  같은 봉 전 종목 기준선(같은 날·같은 진입봉·같은 청산) 대비 초과 — 해석용
  1분봉(네이버 2026-09-18~23, 4일)과 60분봉(Yahoo 2024-10~2026-09, 진입 지연 최대 60분) 층
"""
import os, sys, glob, re, time
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from frictions import tick_size, round_tick  # 읽기만

OUT = os.path.join(ROOT, "results", "arena2", "cand_3")
KIND = os.path.join(ROOT, "data", "raw", "kind", "disclosures.parquet")
DAILY = os.path.join(ROOT, "data", "interim", "krx_daily_yahoo.parquet")
P5 = os.path.join(ROOT, "data", "raw", "hourly", "bars_5m_all.parquet")
P60 = os.path.join(ROOT, "data", "raw", "hourly", "hourly.parquet")
RAW_M = os.path.join(ROOT, "data", "raw", "minute")

FEE, TAX, SLIP = 0.00015, 0.0020, 0.5
INIT = 100_000
T_FROM, T_TO = 9 * 60, 14 * 60 + 30
REACT_MIN = 0.02
LIMIT_BAND = 0.30
BASIS_TOL = 0.002
N_VARIANTS = 6
ALPHA = 0.05 / N_VARIANTS
NBOOT = 10000

GOOD_RE = re.compile(
    r"^(단일판매ㆍ공급계약체결(\(자율공시\))?"
    r"|자기주식취득결정|자기주식취득신탁계약체결결정|주식소각결정|무상증자결정"
    r"|특허권취득\(자율공시\).*|투자판단관련주요경영사항\(특허권취득\)"
    r"|기타경영사항\(자율공시\)\(.*특허권취득.*\))$")
SUPPLY_RE = re.compile(r"^단일판매ㆍ공급계약체결(\(자율공시\))?$")

VARIANTS = [  # name, set, hold(min or 'close'), reaction filter
    ("P", "good", 30, False),
    ("V1", "good", 10, False),
    ("V2", "good", 60, False),
    ("V3", "good", "close", False),
    ("V4", "supply", 30, False),
    ("V5", "good", 30, True),
]


# ── 공시 ────────────────────────────────────────────────────────────────

def norm_title(t):
    return re.sub(r"\s+", "", str(t or ""))


def load_disc(path=KIND):
    d = pd.read_parquet(path)
    d = d[d["code"].notna()].copy()
    d = d.drop_duplicates("acptno")
    d["code"] = d["code"].astype(str).str.zfill(6)
    d["date"] = pd.to_datetime(d["date"])
    hm = d["time"].str.split(":", expand=True).astype(int)
    d["mins"] = hm[0] * 60 + hm[1]
    d["t"] = d["title"].map(norm_title)
    return d


def classify(d):
    """사전 고정 규칙으로 후보 공시 표시. 정정·자회사 제외, 장중만."""
    d = d.copy()
    orig = ~d["t"].str.contains("정정") & ~d["t"].str.contains("자회사")
    intr = (d["mins"] >= T_FROM) & (d["mins"] < T_TO)
    d["base_ok"] = orig & intr
    d["good"] = d["base_ok"] & d["t"].map(lambda s: bool(GOOD_RE.match(s)))
    d["supply"] = d["base_ok"] & d["t"].map(lambda s: bool(SUPPLY_RE.match(s)))
    d["stem"] = d["t"].str.replace(r"^\[[^\]]*\]", "", regex=True).str.replace(r"\(.*$", "", regex=True)
    return d


def first_per_day(ev):
    """한 종목·하루 첫 적격 공시만(시각 → 접수번호 순)."""
    return ev.sort_values(["code", "date", "mins", "acptno"]).drop_duplicates(["code", "date"]).reset_index(drop=True)


# ── 일봉·유니버스 ────────────────────────────────────────────────────────

def load_daily():
    d = pd.read_parquet(DAILY).sort_values(["code", "date"]).reset_index(drop=True)
    d["code"] = d["code"].astype(str).str.zfill(6)
    g = d.groupby("code", sort=False)
    val = d["close"] * d["volume"]
    d["p_close"] = g["close"].shift(1)
    d["p_val"] = val.groupby(d["code"]).shift(1)
    d["p_val20"] = val.groupby(d["code"]).transform(lambda s: s.shift(1).rolling(20, min_periods=15).mean())
    # 전일이 실제 전 거래일인지(종목 데이터 결손 방지): 전 종목 달력의 직전 거래일과 비교
    cal = np.sort(d["date"].unique())
    prev = pd.Series(cal[:-1], index=cal[1:])
    d["p_date"] = g["date"].shift(1)
    d["cal_prev"] = d["date"].map(prev)
    d["uni"] = (d["p_date"] == d["cal_prev"]) & (d["p_close"] >= 1000) & (d["p_val"] >= 1e9) & (d["p_val20"] >= 3e8)
    return d[["code", "date", "open", "close", "p_close", "uni"]].rename(columns={"open": "d_open", "close": "d_close"})


# ── 분봉 큐브 ────────────────────────────────────────────────────────────

class Cube:
    """O/C/V[날짜, 종목, 슬롯]. 슬롯 s 봉은 09:00 + s*R 분에 시작한다(Yahoo·네이버 모두 시작 시각 표기)."""

    def __init__(self, bars, R, nslot, daily, auc=None):
        b = bars
        self.R, self.nslot = R, nslot
        self.days = pd.DatetimeIndex(np.sort(b["date"].unique()))
        self.codes = pd.Index(np.sort(b["code"].unique()))
        di = self.days.get_indexer(b["date"])
        ci = self.codes.get_indexer(b["code"])
        si = ((b["dt"].dt.hour - 9) * 60 + b["dt"].dt.minute).to_numpy() // R
        ok = (si >= 0) & (si < nslot)
        shp = (len(self.days), len(self.codes), nslot)
        self.O = np.full(shp, np.nan, np.float64); self.C = self.O.copy(); self.V = np.zeros(shp, np.float64)
        self.O[di[ok], ci[ok], si[ok]] = b["open"].to_numpy()[ok]
        self.C[di[ok], ci[ok], si[ok]] = b["close"].to_numpy()[ok]
        self.V[di[ok], ci[ok], si[ok]] = b["volume"].to_numpy()[ok]
        # 일봉 정보
        dd = daily[daily["date"].isin(self.days) & daily["code"].isin(self.codes)]
        dI, cI = self.days.get_indexer(dd["date"]), self.codes.get_indexer(dd["code"])
        s2 = shp[:2]
        self.p_close = np.full(s2, np.nan); self.d_open = np.full(s2, np.nan); self.d_close = np.full(s2, np.nan)
        self.uni = np.zeros(s2, bool)
        self.p_close[dI, cI] = dd["p_close"].to_numpy(); self.d_open[dI, cI] = dd["d_open"].to_numpy()
        self.d_close[dI, cI] = dd["d_close"].to_numpy(); self.uni[dI, cI] = dd["uni"].to_numpy()
        # 기준 불일치: 일봉 시가 vs 첫 슬롯 시가 (09:00에 아는 값)
        o0 = self.O[:, :, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            self.basis_ok = np.abs(self.d_open / o0 - 1) <= BASIS_TOL
        self.tradable = self.uni & self.basis_ok & np.isfinite(self.p_close)
        if auc is None:
            self.auc = np.where(self.basis_ok, self.d_close, np.nan)   # KRX 종가 단일가 = Yahoo 일봉 종가
        else:
            self.auc = auc
        with np.errstate(invalid="ignore"):
            self.limit = round_tick(np.nan_to_num(self.p_close) * (1 + LIMIT_BAND))

    def copy_perturbed(self, k):
        """슬롯 k 이후 봉·그날 일봉 종가를 교란한 사본(룩어헤드 검사용)."""
        c = object.__new__(Cube)
        c.__dict__.update(self.__dict__)
        c.O = self.O.copy(); c.C = self.C.copy(); c.V = self.V.copy()
        c.O[:, :, k:] = c.O[:, :, k:] * 7 + 13
        c.C[:, :, k:] = c.C[:, :, k:] * 3 + 11
        c.V[:, :, k:] = 0
        c.d_close = self.d_close * 5 + 1
        c.auc = self.auc * 5 + 1
        return c


def entry_slot(mins, R):
    """시작 시각 >= 접수분+1 인 첫 슬롯."""
    return np.ceil((mins + 1 - 9 * 60) / R).astype(int)


def signals(cube, ev, react):
    """신호 = 진입봉 시작 이전 정보만으로 정해지는 것. (행 인덱스, 슬롯 정보) 반환."""
    dI = cube.days.get_indexer(ev["date"]); cI = cube.codes.get_indexer(ev["code"])
    se = entry_slot(ev["mins"].to_numpy(), cube.R)
    sc = (ev["mins"].to_numpy() - 9 * 60) // cube.R            # 공시가 든 봉
    ok = (dI >= 0) & (cI >= 0) & (se < cube.nslot)
    dI0, cI0 = np.where(ok, dI, 0), np.where(ok, cI, 0)
    ok &= cube.tradable[dI0, cI0]
    r = np.full(len(ev), np.nan)
    if react:
        cprev = np.where(sc > 0, cube.C[dI0, cI0, np.maximum(sc - 1, 0)], cube.p_close[dI0, cI0])
        ccur = cube.C[dI0, cI0, np.clip(sc, 0, cube.nslot - 1)]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = ccur / cprev - 1
        ok &= np.nan_to_num(r, nan=-1) >= REACT_MIN
    assert np.all(se[ok] > sc[ok])                              # 공시가 든 봉에서는 절대 진입하지 않는다
    return pd.DataFrame({"row": np.flatnonzero(ok), "d": dI[ok], "c": cI[ok], "se": se[ok], "sc": sc[ok],
                         "react": r[ok]})


def fills(cube, sig, hold):
    """체결 가능성 검사 + 손익. hold: 분 또는 'close'."""
    d, c, se = sig["d"].to_numpy(), sig["c"].to_numpy(), sig["se"].to_numpy()
    o = cube.O[d, c, se]
    # 거래 여부: 진입 시점부터 5분간 거래량 합(네이버 1분 거래량은 분마다 0이 흔해 5분 합산으로 본다)
    w = max(1, 5 // cube.R)
    v = np.array([cube.V[d[i], c[i], se[i]:se[i] + w].sum() for i in range(len(sig))]) if len(sig) else np.zeros(0)
    halted = ~np.isfinite(o) | (v <= 0)
    locked = np.isfinite(o) & (o >= cube.limit[d, c] * 0.999)
    ok = ~halted & ~locked
    ent = o + SLIP * tick_size(np.nan_to_num(o, nan=1000))
    ext = np.full(len(sig), np.nan); xs = np.full(len(sig), -1)
    if hold == "close":
        ext = cube.auc[d, c].copy()
    else:
        tgt = se + hold // cube.R
        for i in range(len(sig)):
            if not ok[i]:
                continue
            s = tgt[i]
            while s < cube.nslot and not np.isfinite(cube.O[d[i], c[i], s]):   # 봉 결손(정지) → 다음 봉
                s += 1
            if s < cube.nslot:
                p = cube.O[d[i], c[i], s]; ext[i] = p - SLIP * tick_size(p); xs[i] = s
            else:
                ext[i] = cube.auc[d[i], c[i]]
    ok &= np.isfinite(ext)
    net = ext * (1 - FEE - TAX) / (ent * (1 + FEE)) - 1
    gross = ext / ent - 1
    out = sig.copy()
    out["ent"], out["ext"], out["xs"], out["net"], out["gross"] = ent, ext, xs, net, gross
    out["halted"], out["locked"], out["filled"] = halted, locked, ok
    return out


def baseline(cube, tr, hold, cache):
    """같은 날·같은 진입봉·같은 청산 규칙으로 매매가능 전 종목을 샀을 때의 평균 순수익(해석용)."""
    res = np.full(len(tr), np.nan)
    for i, (d, se) in enumerate(zip(tr["d"].to_numpy(), tr["se"].to_numpy())):
        key = (d, se, hold)
        if key not in cache:
            o = cube.O[d, :, se]; v = cube.V[d, :, se]
            ok = cube.tradable[d] & np.isfinite(o) & (v > 0) & (o < cube.limit[d] * 0.999)
            ent = o + SLIP * tick_size(np.nan_to_num(o, nan=1000))
            if hold == "close":
                ext = cube.auc[d]
            else:
                s = se + hold // cube.R
                if s < cube.nslot:
                    p = cube.O[d, :, s]; ext = p - SLIP * tick_size(np.nan_to_num(p, nan=1000))
                else:
                    ext = cube.auc[d]
            n = ext * (1 - FEE - TAX) / (ent * (1 + FEE)) - 1
            n = n[ok & np.isfinite(n)]
            cache[key] = n.mean() if len(n) else np.nan
        res[i] = cache[key]
    return res


# ── 통계 ────────────────────────────────────────────────────────────────

def boot(x, dates, n=NBOOT, seed=0):
    s = pd.DataFrame({"d": dates, "x": x}).groupby("d")["x"].agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(s), (n, len(s)))
    bs = s["sum"].to_numpy()[k].sum(1) / s["size"].to_numpy()[k].sum(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5), (bs <= 0).mean()


def sim(t_in, t_out, ent, ext, init=INIT):
    """10만원, 한 번에 한 종목, 정수 주, 시간순, 비어 있을 때만. (최종, 매매수, MDD)"""
    order = np.argsort(t_in, kind="stable")
    cash, free, n, peak, mdd = float(init), np.datetime64("1970-01-01"), 0, float(init), 0.0
    for j in order:
        if t_in[j] < free:
            continue
        q = int(cash // (ent[j] * (1 + FEE)))
        if q < 1:
            continue
        cash += q * ext[j] * (1 - FEE - TAX) - q * ent[j] * (1 + FEE)
        free = t_out[j]; n += 1
        peak = max(peak, cash); mdd = min(mdd, cash / peak - 1)
    return round(cash), n, mdd


def times(cube, tr, hold):
    day = cube.days[tr["d"].to_numpy()].to_numpy()
    t_in = day + ((9 * 60 + tr["se"].to_numpy() * cube.R) * 60).astype("timedelta64[s]")
    if hold == "close":
        t_out = day + np.timedelta64(15 * 3600 + 30 * 60, "s")
    else:
        xs = tr["xs"].to_numpy()
        mins = np.where(xs >= 0, 9 * 60 + xs * cube.R, 15 * 60 + 30)
        t_out = day + (mins * 60).astype("timedelta64[s]")
    return t_in, t_out


def summarize(name, tier, cube, tr, hold, ev_n, sig_n, bl_cache):
    row = {"tier": tier, "variant": name, "hold": hold, "events": ev_n, "signals": sig_n,
           "skip_halt": int(tr["halted"].sum()), "skip_limitup": int(tr["locked"].sum())}
    f = tr[tr["filled"]].copy()
    row["n"] = len(f)
    if len(f) < 3:
        return row, f
    dates = cube.days[f["d"].to_numpy()].to_numpy()
    net = f["net"].to_numpy()
    lo, hi, p0 = boot(net, dates)
    ud = np.sort(np.unique(dates)); cut = ud[len(ud) // 2]
    t_in, t_out = times(cube, f, hold)
    fin, nt, mdd = sim(t_in, t_out, f["ent"].to_numpy(), f["ext"].to_numpy())
    f["bl"] = baseline(cube, f, hold, bl_cache)
    exc = (f["net"] - f["bl"]).to_numpy()
    elo, ehi, ep0 = boot(exc[np.isfinite(exc)], dates[np.isfinite(exc)], seed=1)
    row.update({
        "days": len(ud), "first": str(pd.Timestamp(ud[0]).date()), "last": str(pd.Timestamp(ud[-1]).date()),
        "win_rate": (net > 0).mean(), "gross_%": f["gross"].mean() * 100, "net_%": net.mean() * 100,
        "median_%": np.median(net) * 100, "ci_lo_%": lo * 100, "ci_hi_%": hi * 100, "p_le0": p0,
        "h1_%": net[dates < cut].mean() * 100, "h2_%": net[dates >= cut].mean() * 100,
        "sim_final": fin, "sim_trades": nt, "sim_mdd_%": mdd * 100,
        "samebar_mkt_%": np.nanmean(f["bl"]) * 100, "excess_%": np.nanmean(exc) * 100,
        "excess_lo_%": elo * 100, "excess_hi_%": ehi * 100, "excess_p_le0": ep0,
    })
    row["pass"] = bool(row["net_%"] > 0 and p0 < ALPHA and row["h1_%"] > 0 and row["h2_%"] > 0 and fin > INIT)
    f["date"] = dates
    f["t_in"] = t_in
    return row, f


# ── 패널 적재 ────────────────────────────────────────────────────────────

def load_5m(daily, last_day):
    m = pd.read_parquet(P5)
    m["dt"] = m["dt"].dt.tz_localize(None)
    m["date"] = m["dt"].dt.normalize()
    m = m[(m["date"] <= last_day)]
    return Cube(m, 5, 72, daily)


def load_60m(daily, first_day, last_day):
    m = pd.read_parquet(P60)
    m["dt"] = m["dt"].dt.tz_localize(None)
    m["date"] = m["dt"].dt.normalize()
    m = m[(m["date"] >= first_day) & (m["date"] <= last_day)]
    return Cube(m, 60, 6, daily)


def load_1m(daily, last_day):
    fs = sorted(glob.glob(os.path.join(RAW_M, "*.parquet")))
    m = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    m["date"] = m["dt"].dt.normalize()
    m = m[m["date"] <= last_day]
    hm = m["dt"].dt.hour * 100 + m["dt"].dt.minute
    auc = m[hm == 1530][["code", "date", "close"]]
    m = m[(hm >= 900) & (hm <= 1519)]                      # 15:20~15:30 동시호가·15:30 이후 NXT 제거
    cube = Cube(m, 1, 380, daily)
    a = np.full(cube.p_close.shape, np.nan)
    dI, cI = cube.days.get_indexer(auc["date"]), cube.codes.get_indexer(auc["code"])
    k = (dI >= 0) & (cI >= 0)
    a[dI[k], cI[k]] = auc["close"].to_numpy()[k]
    cube.auc = np.where(cube.basis_ok, a, np.nan)            # 네이버 15:30 봉 = 종가 단일가
    return cube


# ── 합성 자체검사 ─────────────────────────────────────────────────────────

def selftest():
    n_chk = 0
    # 1) 진입 슬롯: 접수분이 든 봉은 절대 안 쓴다
    assert list(entry_slot(np.array([603, 604, 605, 600, 540, 869]), 5)) == [13, 13, 14, 13, 1, 66]; n_chk += 1
    assert list(entry_slot(np.array([603, 540]), 1)) == [64, 1]; n_chk += 1
    assert list(entry_slot(np.array([600, 659, 540]), 60)) == [2, 2, 1]; n_chk += 1
    # 합성 시장: 2일 × 3종목 × 72슬롯
    days = [pd.Timestamp("2030-01-02"), pd.Timestamp("2030-01-03")]
    rows = []
    for D in days:
        for code, base in (("000001", 10000.0), ("000002", 10000.0), ("000003", 10000.0)):
            for s in range(72):
                p = base
                if code == "000001" and D == days[1] and s >= 14:      # 10:10 봉부터 +3% 계단
                    p = base * 1.03
                if code == "000002" and D == days[1] and s >= 13:      # 공시가 든 10:05 봉 안에서 이미 +3%
                    p = base * 1.03
                rows.append({"code": code, "date": D, "dt": D + pd.Timedelta(minutes=540 + 5 * s),
                             "open": p, "close": p, "volume": 100})
    bars = pd.DataFrame(rows)
    daily = pd.DataFrame([{"code": c, "date": D, "d_open": 10000.0, "d_close": 10000.0 * (1.03 if (c != "000003" and D == days[1]) else 1),
                           "p_close": 10000.0, "uni": True} for D in days for c in ("000001", "000002", "000003")])
    cube = Cube(bars, 5, 72, daily)
    ev = pd.DataFrame({"code": ["000001", "000002"], "date": [days[1]] * 2, "mins": [605, 603]})
    # 000001: 10:05 접수 → 진입 10:10(슬롯 14) 시가 = 10300 (이미 오른 뒤라 먹을 게 없다)
    # 000002: 10:03 접수 → 진입 10:05(슬롯 13) 시가 = 10300
    s = signals(cube, ev, False)
    assert list(s["se"]) == [14, 13]; n_chk += 1
    f = fills(cube, s, 30)
    t = 10300 + 0.5 * 10
    exp = (10300 - 0.5 * 10) * (1 - FEE - TAX) / (t * (1 + FEE)) - 1
    assert np.allclose(f["net"], exp), f; n_chk += 1
    # 계단이 진입 '후'에 오면 잡힌다: 10:03 접수, 계단 슬롯 14 → 진입 13(10000) → 청산 19(10300)
    ev2 = pd.DataFrame({"code": ["000001"], "date": [days[1]], "mins": [603]})
    f2 = fills(cube, signals(cube, ev2, False), 30)
    exp2 = (10300 - 5) * (1 - FEE - TAX) / (10005 * (1 + FEE)) - 1
    assert abs(f2["net"].iloc[0] - exp2) < 1e-12; n_chk += 1
    # 반응 필터: 000002 공시봉(슬롯 12, 10:00~10:05)은 +0% → V5 불통과. 슬롯 13 공시(10:05~)면 +3% → 통과
    assert len(signals(cube, ev.iloc[[1]].reset_index(drop=True), True)) == 0; n_chk += 1
    ev3 = pd.DataFrame({"code": ["000002"], "date": [days[1]], "mins": [606]})
    assert len(signals(cube, ev3, True)) == 1; n_chk += 1
    # 정지(거래량 0) → 진입 불가
    c2 = cube.copy_perturbed(72); c2.V = cube.V.copy(); c2.V[1, 0, 13] = 0
    assert not fills(c2, signals(c2, ev2, False), 30)["filled"].iloc[0]; n_chk += 1
    # 상한가 잠김 → 진입 불가
    c3 = object.__new__(Cube); c3.__dict__.update(cube.__dict__); c3.limit = np.full_like(cube.limit, 10000.0)
    assert fills(c3, signals(c3, ev2, False), 30)["locked"].iloc[0]; n_chk += 1
    # 기준 불일치 → 신호 없음
    daily_b = daily.copy(); daily_b.loc[(daily_b["code"] == "000001") & (daily_b["date"] == days[1]), "d_open"] = 10100
    assert len(signals(Cube(bars, 5, 72, daily_b), ev2, False)) == 0; n_chk += 1
    # 종가 청산 + 15:00 넘는 청산은 종가 단일가(스프레드 0)
    ev4 = pd.DataFrame({"code": ["000003"], "date": [days[1]], "mins": [14 * 60 + 29]})
    f4 = fills(cube, signals(cube, ev4, False), 30)
    assert f4["xs"].iloc[0] == -1 and abs(f4["ext"].iloc[0] - 10000) < 1e-9; n_chk += 1
    # 룩어헤드 교란: 진입 슬롯 이후를 바꿔도 신호(반응 필터 포함) 불변
    ev5 = pd.DataFrame({"code": ["000002", "000001"], "date": [days[1]] * 2, "mins": [606, 603]})
    for react in (False, True):
        a = signals(cube, ev5, react)
        assert len(a) >= 1
        for k in range(1, 72):
            b = signals(cube.copy_perturbed(k), ev5, react)
            A = set(map(tuple, a.loc[a["se"] <= k, ["row", "se"]].to_numpy()))
            B = set(map(tuple, b.loc[b["se"] <= k, ["row", "se"]].to_numpy()))
            assert A == B, (react, k)
    # 반대로 누수 구현(진입봉 종가로 반응 판정)이면 이 검사가 잡아야 한다
    leak = lambda cb: (cb.C[1, 1, 14] / cb.C[1, 1, 13] - 1)
    assert leak(cube) != leak(cube.copy_perturbed(14))
    n_chk += 1
    # 정정·자회사·장외 시각 제외, 중복 제거, 하루 1건
    dd = pd.DataFrame({"t": ["단일판매ㆍ공급계약체결", "[정정]단일판매ㆍ공급계약체결", "단일판매ㆍ공급계약체결(자회사의주요경영사항)",
                             "단일판매ㆍ공급계약체결", "주식소각결정", "영업(잠정)실적(공정공시)", "자기주식취득결과보고서"],
                       "mins": [600, 600, 600, 15 * 60 + 5, 610, 600, 600]})
    cl = classify(dd)
    assert list(cl["good"]) == [True, False, False, False, True, False, False]; n_chk += 1
    fp = first_per_day(pd.DataFrame({"code": ["1", "1", "2"], "date": [days[0]] * 3, "mins": [610, 600, 600], "acptno": ["b", "a", "c"]}))
    assert list(fp["mins"]) == [600, 600] and len(fp) == 2; n_chk += 1
    # 시뮬 정수 주
    fin, n, mdd = sim(np.array([np.datetime64("2030-01-02T10:00")]), np.array([np.datetime64("2030-01-02T10:30")]),
                      np.array([30000.0]), np.array([30300.0]))
    assert n == 1 and fin == round(INIT + 3 * 30300 * (1 - FEE - TAX) - 3 * 30000 * (1 + FEE)); n_chk += 1
    # 부트스트랩: 모두 양수면 P(<=0)=0
    assert boot(np.array([0.01, 0.02, 0.03]), np.array([1, 2, 3]))[2] == 0; n_chk += 1
    print(f"selftest OK ({n_chk} checks)")


def lookahead_real(cube, ev, name):
    """실데이터 교란 검사: 슬롯 k 이후를 바꿔도 진입 슬롯 <= k 인 신호는 그대로여야 한다."""
    for react in (False, True):
        a = signals(cube, ev, react)
        for k in (6, 18, 36, 54):
            b = signals(cube.copy_perturbed(k), ev, react)
            A = set(map(tuple, a.loc[a["se"] <= k, ["row", "se"]].to_numpy()))
            B = set(map(tuple, b.loc[b["se"] <= k, ["row", "se"]].to_numpy()))
            assert A == B, (name, react, k, len(A ^ B))
    print(f"  룩어헤드 교란 검사 OK ({name})")


# ── 실행 ────────────────────────────────────────────────────────────────

def event_profile(cube, ev):
    """(사후 기술) 공시봉 앞 종가 기준 누적 경로: 우리가 놓친 몫과 진입 후 경로, 비용 전."""
    sig = signals(cube, ev, False)
    d, c, se, sc = sig["d"].to_numpy(), sig["c"].to_numpy(), sig["se"].to_numpy(), sig["sc"].to_numpy()
    ref = np.where(sc > 0, cube.C[d, c, np.maximum(sc - 1, 0)], cube.p_close[d, c])
    o_e = cube.O[d, c, se]
    rows = {"missed(공시봉 전 종가→진입 시가)": np.nanmean(o_e / ref - 1)}
    for k in (1, 2, 3, 6, 12):
        s = se + k
        v = np.where(s < cube.nslot, cube.O[d, c, np.minimum(s, cube.nslot - 1)], np.nan)
        rows[f"진입 시가→+{k * cube.R}분 시가"] = np.nanmean(v / o_e - 1)
    rows["진입 시가→종가"] = np.nanmean(cube.auc[d, c] / o_e - 1)
    return pd.Series(rows) * 100


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    selftest()
    disc = classify(load_disc())
    kind_last = disc["date"].max()
    daily = load_daily()
    ev_all = disc[disc["base_ok"]]
    ev = {"good": first_per_day(disc[disc["good"]]), "supply": first_per_day(disc[disc["supply"]])}
    rows, trades = [], []

    tiers = {}
    print("5분봉 적재...", flush=True)
    tiers["5m"] = load_5m(daily, kind_last)
    print(f"  {len(tiers['5m'].days)}일 x {len(tiers['5m'].codes)}종목  ({time.time() - t0:.0f}s)", flush=True)
    lookahead_real(tiers["5m"], ev["good"], "5m")

    for tier in ("5m", "1m", "60m"):
        if tier == "1m":
            tiers["1m"] = load_1m(daily, kind_last)
        if tier == "60m":
            tiers["60m"] = load_60m(daily, pd.Timestamp("2024-10-02"), kind_last)
        cube = tiers[tier]
        cache = {}
        var = VARIANTS if tier != "60m" else [("P60", "good", 60, False), ("V3_60", "good", "close", False),
                                               ("V4_60", "supply", 60, False)]
        if tier == "1m":
            var = [("P", "good", 30, False), ("V1", "good", 10, False), ("V3", "good", "close", False)]
        for name, st, hold, react in var:
            e = ev[st]
            e = e[e["date"].isin(cube.days)].reset_index(drop=True)
            sig = signals(cube, e, react)
            tr = fills(cube, sig, hold)
            r, f = summarize(name, tier, cube, tr, hold, len(e), len(sig), cache)
            dI, cI = cube.days.get_indexer(e["date"]), cube.codes.get_indexer(e["code"])
            inc = (dI >= 0) & (cI >= 0)
            r["in_panel"] = int(inc.sum())
            r["in_universe"] = int(cube.uni[dI[inc], cI[inc]].sum())
            r["basis_ok"] = int(cube.tradable[dI[inc], cI[inc]].sum())
            rows.append(r)
            if len(f):
                f = f.assign(tier=tier, variant=name, code=cube.codes[f["c"]],
                             title=e.loc[f["row"], "t"].to_numpy(), disc_min=e.loc[f["row"], "mins"].to_numpy())
                trades.append(f.drop(columns=["filled"]))
            print(f"  [{tier}] {name:6s} n={r.get('n', 0):4d} net={r.get('net_%', np.nan):+.3f}% "
                  f"CI=[{r.get('ci_lo_%', np.nan):+.3f},{r.get('ci_hi_%', np.nan):+.3f}] P<=0={r.get('p_le0', np.nan):.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    # (사후 민감도, 판정 아님) 유동성 하한을 풀면: 전일 종가 >= 1,000원 + 기준 일치만
    c5 = tiers["5m"]
    cl = object.__new__(Cube); cl.__dict__.update(c5.__dict__)
    cl.tradable = c5.basis_ok & np.isfinite(c5.p_close) & (np.nan_to_num(c5.p_close) >= 1000)
    for name, st, hold in (("S_noliq_P", "good", 30), ("S_noliq_V1", "good", 10), ("S_noliq_V4", "supply", 30)):
        e = ev[st][ev[st]["date"].isin(cl.days)].reset_index(drop=True)
        sig = signals(cl, e, False)
        r, f = summarize(name, "5m", cl, fills(cl, sig, hold), hold, len(e), len(sig), {})
        rows.append(r)
        print(f"  [5m] {name} n={r.get('n', 0)} net={r.get('net_%', np.nan):+.3f}% "
              f"CI=[{r.get('ci_lo_%', np.nan):+.3f},{r.get('ci_hi_%', np.nan):+.3f}] gross={r.get('gross_%', np.nan):+.3f}%", flush=True)

    # 데이터로 고른 유형 D (5분봉 앞 절반 설계 → 뒤 절반 검증)
    cube = tiers["5m"]
    ud = cube.days[cube.days <= kind_last]
    cut = ud[len(ud) // 2]
    # 유형별로 하루 1건을 따로 잡는다
    pool = ev_all[ev_all["date"].isin(cube.days)].sort_values(["code", "date", "mins", "acptno"]) \
        .drop_duplicates(["stem", "code", "date"]).reset_index(drop=True)
    sig = signals(cube, pool, False)
    tr = fills(cube, sig, 30)
    tr = tr[tr["filled"]].copy()
    tr["stem"] = pool.loc[tr["row"], "stem"].to_numpy()
    tr["date"] = cube.days[tr["d"].to_numpy()]
    des, val = tr[tr["date"] < cut], tr[tr["date"] >= cut]
    cat = des.groupby("stem")["net"].agg(["size", "mean"]).rename(columns={"size": "n_design", "mean": "net_design"})
    cat = cat.join(val.groupby("stem")["net"].agg(["size", "mean"]).rename(columns={"size": "n_valid", "mean": "net_valid"}))
    cat[["net_design", "net_valid"]] *= 100
    cat = cat.sort_values("net_design", ascending=False)
    cat.to_csv(os.path.join(OUT, "category_design_valid_5m.csv"), encoding="utf-8-sig")
    elig = cat[cat["n_design"] >= 20]
    best = elig.index[0]
    vv = val[val["stem"] == best]
    dsel = {"tier": "5m", "variant": f"D[{best}] 검증절반", "hold": 30, "n": len(vv),
            "design_net_%": elig.iloc[0]["net_design"], "design_n": int(elig.iloc[0]["n_design"])}
    if len(vv) >= 3:
        lo, hi, p0 = boot(vv["net"].to_numpy(), vv["date"].to_numpy())
        t_in, t_out = times(cube, vv, 30)
        fin, nt, mdd = sim(t_in, t_out, vv["ent"].to_numpy(), vv["ext"].to_numpy())
        dsel.update({"days": vv["date"].nunique(), "net_%": vv["net"].mean() * 100, "ci_lo_%": lo * 100,
                     "ci_hi_%": hi * 100, "p_le0": p0, "win_rate": (vv["net"] > 0).mean(),
                     "sim_final": fin, "sim_trades": nt, "sim_mdd_%": mdd * 100})
    rows.append(dsel)
    print(f"  D 선택={best} 설계 {dsel['design_net_%']:+.3f}% (n={dsel['design_n']}) → 검증 "
          f"{dsel.get('net_%', np.nan):+.3f}% (n={dsel['n']})", flush=True)

    # 기술: 반응 경로
    prof = pd.DataFrame({"good_5m": event_profile(tiers["5m"], ev["good"][ev["good"]["date"].isin(tiers["5m"].days)].reset_index(drop=True)),
                         "supply_5m": event_profile(tiers["5m"], ev["supply"][ev["supply"]["date"].isin(tiers["5m"].days)].reset_index(drop=True)),
                         "good_1m": event_profile(tiers["1m"], ev["good"][ev["good"]["date"].isin(tiers["1m"].days)].reset_index(drop=True))})
    prof.to_csv(os.path.join(OUT, "reaction_profile.csv"), encoding="utf-8-sig")
    print(prof.round(3).to_string())

    # 비용 분해: P의 비용 전·세금만 뺀 값
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(OUT, "summary.csv"), index=False, encoding="utf-8-sig")
    tr_all = pd.concat(trades, ignore_index=True)
    tr_all[["tier", "variant", "date", "code", "title", "disc_min", "se", "xs", "react", "ent", "ext", "gross", "net",
            "bl", "t_in"]].to_csv(os.path.join(OUT, "trades.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    cols = ["tier", "variant", "hold", "events", "n", "days", "win_rate", "gross_%", "net_%", "ci_lo_%", "ci_hi_%",
            "p_le0", "h1_%", "h2_%", "sim_final", "sim_trades", "sim_mdd_%", "samebar_mkt_%", "excess_%", "excess_p_le0",
            "in_panel", "in_universe", "basis_ok", "signals", "skip_halt", "skip_limitup", "pass"]
    print(summ[[c for c in cols if c in summ]].round(4).to_string())
    print(f"α(본페로니) = {ALPHA:.4f}, 총 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
