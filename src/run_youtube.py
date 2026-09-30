# -*- coding: utf-8 -*-
"""유튜브 인기 단타·스캘핑 기법 검정 — 영상이 말한 규칙 그대로.

영상 선정: 유튜브 검색(스캘핑/단타 매매기법, 1분봉·3분봉, 눌림목, 돌파, 시초가, 상한가) 조회수 상위에서
         **진입·청산 규칙을 말로 특정한 영상**만 골랐다. 자막(자동생성)에서 규칙을 옮겨 적었다.

  Y1 주식단테   「이거 하나만 딱 이해하면 참 쉬운 시초가 단타기법」(129만) + 「5분봉 단타 영업비밀」(79만)
     5분봉. 일목 기준선(26)을 거래량 터진 장대양봉이 끌어올린 급등주 → 5선·기준선까지 눌렸다가
     기준선 위 양봉 마감 시 매수. 손절 = 기준선 이탈.
  Y2 차트영웅   「평생 써먹는 시초가 매매법」(52만)
     저항이던 일봉 이평선(10/20/60/120) 위에서 갭상승 시작한 종목 → 시가 아래로 밀렸다가
     시가를 재돌파할 때 매수. 손절 = 그 이평선. 매도 = 1분봉 5선 이탈.
  Y3 양매매윤   「하루 30만원 평생 써먹는 3분봉 단타매매 기법」(11만)
     조건검색: 거래대금 상위 150 + 1분 거래대금 10억 + (전일대비 또는 저가대비 +7%).
     3분봉에서 5이평을 훼손하지 않는 거래량 감소 음봉에 매수. 손절 = 기준봉(장대양봉) 절반.
  Y4 1분봉 돌파 「수익률 1,824% … 1분봉 돌파매매법 공개」(키움 영웅전 우승자, 51만)
     1분봉 고저폭 1% 이상 종목 → 전고점 돌파에 큰 체결(≥5천만원)이 붙으면 매수.
     돌파 실패 시 즉시 매도, 큰 매도 체결이 나오면 따라 판다.
  Y5 슈퍼트레이더 「시초가 단타매매법, 캔들 하나면 크게 먹습니다」(23만)
     첫 30분봉 고가선. 5분봉 종가가 위에서 마감 → 모멘텀 캔들이면 즉시, 아니면 고가선 리테스트 후 매수.
     손절 = 돌파 캔들 저가(리테스트는 고가선 아래). 익절 = 손익비 2:1.
  Y6 시윤주식   「무조건 3가지 철칙」(173만)
     "1%는 금방 준다. 목표 1%, 손절 -1%." → Y1~Y5·Y7 진입에 익절 1%/손절 1%를 씌워 본다.
  Y7 대왕개미   「10분만에 주식 단타 기초 마스터하기」(130만)
     거래대금 상위에서 가장 많이 오른 대장주를 산다. %로 팔지 말고 대장 자리를 잃으면 판다.
     오르면 불타기(추가매수), 떨어지면 짧게 손절.
  Y8 상한가 따라잡기(상따) 「소액상따 … 7주 만에 1,230%」(키움 영웅전, 47만) 등
     상한가에 닿는 순간 상한가로 매수, 다음날 시가 매도.

두 층: 1분봉(네이버 6거래일, 전 종목) / 5분봉(Yahoo 약 58거래일, 전 종목). 체결 모델은 scalp_engine.
전일 종가·이평선·상한가는 KRX 종가(Yahoo 일봉) 기준 — 네이버 일봉 종가는 NXT 최종가라서 쓰지 않는다.
"""
import os, sys, glob, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import INTERIM, RESULTS, DATA, RAW_H
from scalp_engine import Book, FEE, TAX
from frictions import tick_size, round_tick
from run_scalp import summarize, sim_100k

RAW_M = os.path.join(DATA, "raw", "minute")
FIVE = "bars_5m_all.parquet"      # 전 종목 5분봉(fetch_5m_all). 723종목 풀(bars_5m)은 사후선택이라 쓰지 않는다
SLIP = 0.5


# ── 일봉: 유니버스·이평선·다음날 시가 ─────────────────────────────────────

def daily_long():
    """KRX 종가 기준 일봉(Yahoo). 네이버 일봉 종가는 NXT 애프터마켓 최종가라 쓰지 않는다(fetch_krx_close 참조)."""
    d = pd.read_parquet(os.path.join(INTERIM, "krx_daily_yahoo.parquet"))
    return d.sort_values(["code", "date"]).reset_index(drop=True)


def universe_all(d, days):
    """매매일 D의 매매가능 종목과 D-1 기준 값들. 공통 필터는 run_scalp와 같다."""
    d = d.copy()
    d["val"] = d["close"] * d["volume"]
    g = d.groupby("code")
    d["val_ma20"] = g["val"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    for w in (10, 20, 60, 120):
        d[f"ma{w}"] = g["close"].transform(lambda s: s.rolling(w, min_periods=w).mean())
    d["next_open"] = g["open"].shift(-1)
    d["next_date"] = g["date"].shift(-1)
    cal = np.sort(d["date"].unique())
    prev = dict(zip(cal[1:], cal[:-1]))
    rows = []
    for D in days:
        P = prev.get(np.datetime64(D))
        if P is None:
            continue
        x = d[d["date"] == P].copy()
        x = x[(x["close"] >= 1000) & (x["val"] >= 1e9) & (x["val_ma20"] >= 3e8)]
        x["rank_val"] = x["val"].rank(ascending=False)
        x["rvol"] = x["val"] / x["val_ma20"]
        x["rank_rvol"] = x["rvol"].rank(ascending=False)
        x["inplay"] = (x["rank_val"] <= 30) | (x["rank_rvol"] <= 30)
        x["liquid"] = x["rank_val"] <= 100
        x = x.rename(columns={"close": "p_close"})
        x["date"] = pd.Timestamp(D)
        rows.append(x[["date", "code", "p_close", "inplay", "liquid"] + [f"ma{w}" for w in (10, 20, 60, 120)]])
    u = pd.concat(rows, ignore_index=True)
    nx = d[["code", "date", "next_open", "next_date", "open", "close"]].rename(
        columns={"open": "d_open", "close": "d_close"})
    return u.merge(nx, on=["code", "date"], how="left")


# ── 분봉 패널 ────────────────────────────────────────────────────────────

def base_panel(tier, uni):
    if tier == "1m":
        m = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(RAW_M, "*.parquet")))],
                      ignore_index=True)
        m["date"] = m["dt"].dt.normalize()
        hm = m["dt"].dt.hour * 100 + m["dt"].dt.minute
        auc = m[hm == 1530][["code", "date", "close"]].rename(columns={"close": "close_auc"})
        m = m[(hm >= 900) & (hm <= 1519)].merge(auc, on=["code", "date"], how="left")   # NXT 제거
        R = 1
    else:
        m = pd.read_parquet(os.path.join(RAW_H, FIVE))
        m["dt"] = m["dt"].dt.tz_localize(None)
        m["date"] = m["dt"].dt.normalize()
        m = m[m["date"] < pd.Timestamp.now().normalize()]             # 장중 수집된 당일 봉 제외
        hm = m["dt"].dt.hour * 100 + m["dt"].dt.minute
        m = m[(hm >= 900) & (hm <= 1515)].copy()
        m["close_auc"] = np.nan
        R = 5
    # 지표를 날짜를 넘어 연속으로 계산하려고 한 번이라도 매매가능했던 종목은 모든 날을 남긴다
    m = m[m["code"].isin(set(uni["code"]))]
    m = m.merge(uni, on=["date", "code"], how="left")
    m = m.sort_values(["code", "dt"]).reset_index(drop=True)
    # 일봉(Yahoo)은 이후 권리락·분할로 수정된 가격이고 분봉은 원가격이다. 같은 날 시가가 안 맞는 종목일은
    # 전일종가·갭·상한가가 틀어지므로 뺀다(본 연구 함정 4와 같은 원리). 전체의 0.17%.
    o_first = m.groupby(["code", "date"])["open"].transform("first")
    basis_ok = (m["d_open"] / o_first - 1).abs() <= 0.002
    m["tradable"] = m["p_close"].notna() & basis_ok
    if tier == "5m":
        # Yahoo 5분봉은 14:55 봉(~15:00)에서 끝난다. 장마감 청산은 KRX 종가 단일가(일봉 종가)로 한다.
        m["close_auc"] = np.where(basis_ok, m["d_close"], np.nan)
    m["hm"] = m["dt"].dt.hour * 100 + m["dt"].dt.minute
    return m, R


def aggregate(m, R, baseR):
    """base 봉을 R분봉으로 묶는다. 'end'는 봉이 끝나는 시각 = 신호 확인 시각."""
    if R == baseR:
        b = m.copy()
    else:
        slot = ((m["dt"].dt.hour - 9) * 60 + m["dt"].dt.minute) // R
        key = [m["code"], m["date"], slot.rename("slot")]
        b = m.groupby(key, sort=True).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                          close=("close", "last"), volume=("volume", "sum")).reset_index()
        b["dt"] = b["date"] + pd.to_timedelta(9 * 60 + b["slot"] * R, unit="m")
        extra = m.drop_duplicates(["code", "date"]).drop(
            columns=["dt", "open", "high", "low", "close", "volume", "hm"])
        b = b.drop(columns="slot").merge(extra, on=["code", "date"], how="left")
    b["end"] = b["dt"] + pd.Timedelta(minutes=R)
    b["hm"] = b["dt"].dt.hour * 100 + b["dt"].dt.minute
    return features(b.sort_values(["code", "dt"]).reset_index(drop=True))


def features(b):
    g = b.groupby("code", sort=False)                  # 날짜를 넘어 연속 (HTS와 같은 방식)
    b["ma5"] = g["close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    b["kijun"] = (g["high"].transform(lambda s: s.rolling(26, min_periods=26).max()) +
                  g["low"].transform(lambda s: s.rolling(26, min_periods=26).min())) / 2
    b["v_ma20"] = g["volume"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())
    d = b.groupby(["code", "date"], sort=False)
    b["k"] = d.cumcount()
    b["o0"] = d["open"].transform("first")
    b["val"] = b["close"] * b["volume"]
    b["cumval"] = d["val"].cumsum()
    b["lo_sofar"] = d["low"].cummin()
    b["hod_prev"] = d["high"].transform(lambda s: s.cummax().shift(1))
    b["ret_p"] = b["close"] / b["p_close"] - 1                     # 전일 종가 대비
    for c in ("close", "open", "volume", "kijun"):
        b[c + "_p"] = d[c].shift(1)
    b["bull"] = b["close"] > b["open"]
    b["tick"] = tick_size(b["close"].to_numpy())
    return b


def exec_index(b, base):
    """R분봉 신호(봉 종가 확인) → base 패널에서 봉 종료 시각 이후 첫 봉의 인덱스. 없으면 -1.
    base는 (종목, 시각) 순 정렬이라 (종목일 번호, 분) 복합키가 단조 증가한다."""
    km = (base["code"] + base["date"].dt.strftime("%Y%m%d")).to_numpy()
    gid = {k: i for i, k in enumerate(pd.unique(km))}
    gm = np.array([gid[k] for k in km], dtype=np.int64)
    kb = (b["code"] + b["date"].dt.strftime("%Y%m%d")).to_numpy()
    gb = np.array([gid.get(k, -1) for k in kb], dtype=np.int64)
    mins = lambda t: (t.to_numpy().astype("datetime64[m]").astype(np.int64))
    BIG = 10 ** 8
    key_m = gm * BIG + mins(base["dt"])
    assert np.all(np.diff(key_m) > 0)
    key_b = gb * BIG + mins(b["end"])
    j = np.searchsorted(key_m, key_b)
    ok = (gb >= 0) & (j < len(key_m))
    ok[ok] &= gm[j[ok]] == gb[ok]
    return np.where(ok, j, -1)


def flag_to_base(b, flag, base, ex_idx):
    f = np.zeros(len(base), dtype=bool)
    j = ex_idx[flag.fillna(False).to_numpy() & (ex_idx >= 0)]
    f[j] = True
    return f


def pick(b, cond, cap=1, cool=0):
    idx = np.flatnonzero(cond.fillna(False).to_numpy() & b["tradable"].to_numpy())
    code, date, k = b["code"].to_numpy(), b["date"].to_numpy(), b["k"].to_numpy()
    keep, last, cnt, lk = [], None, 0, -10 ** 9
    for i in idx:
        key = (code[i], date[i])
        if key != last:
            last, cnt, lk = key, 0, -10 ** 9
        if cnt >= cap or k[i] - lk < max(cool, 1):
            continue
        keep.append(i)
        cnt += 1
        lk = k[i]
    return np.asarray(keep, dtype=np.int64)


# ── 기법 ────────────────────────────────────────────────────────────────
# 각 함수는 (신호 봉 인덱스, 손절가, 익절 규칙 dict, 이탈 flag Series) 목록을 돌려준다.

def y1_dante(b):
    brk = (b["close"] > b["kijun"]) & (b["close"] / b["open"] - 1 >= 0.02) & (b["volume"] >= 3 * b["v_ma20"])
    armed = brk.groupby([b["code"], b["date"]]).transform(lambda s: s.cummax().shift(1)).fillna(False).astype(bool)
    touch = b["low"] <= np.maximum(b["ma5"], b["kijun"]) * 1.003
    cond = armed & touch & (b["close"] > b["kijun"]) & b["bull"] & (b["ret_p"] >= 0.05) & \
           (b["kijun"] >= b["kijun_p"])
    i = pick(b, cond, cap=2, cool=3)
    sl = b["kijun"].to_numpy()[i] - b["tick"].to_numpy()[i]
    return i, sl, {}, b["close"] < b["kijun"]


def y2_hero(b, base):
    mas = b[["ma10", "ma20", "ma60", "ma120"]].to_numpy()
    pc, o0 = b["p_close"].to_numpy()[:, None], b["o0"].to_numpy()[:, None]
    crossed = np.where((pc < mas) & (mas <= o0), mas, np.nan)          # 전일엔 저항, 시가는 그 위
    line = np.nanmax(np.where(np.isnan(crossed), -np.inf, crossed), axis=1)
    line = np.where(np.isinf(line), np.nan, line)
    gap = b["o0"] / b["p_close"] - 1
    dipped = b["lo_sofar"] < b["o0"]
    cond = (gap >= 0.01) & ~np.isnan(line) & dipped & (b["close"] > b["o0"]) & (b["close_p"] <= b["o0"]) & \
           (b["hm"] <= 1030)
    i = pick(b, pd.Series(cond, index=b.index), cap=1)
    sl = np.maximum(line[i] - b["tick"].to_numpy()[i], b["close"].to_numpy()[i] * 0.95)
    # 매도 = 1분봉(5분봉 층은 5분봉) 5선 이탈. base 해상도에서 계산한다.
    ma5b = base.groupby("code", sort=False)["close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    return i, sl, {}, (base["close"] < ma5b)


def y3_yang(b, R):
    rank = b[b["tradable"]].groupby("dt")["cumval"].rank(ascending=False).reindex(b.index)
    trig = b["bull"] & (b["val"] >= 1e9 * R / 2) & (rank <= 150) & \
           ((b["ret_p"] >= 0.07) | (b["close"] / b["lo_sofar"] - 1 >= 0.07))
    mid = ((b["open"] + b["close"]) / 2).where(trig)
    grp = [b["code"], b["date"]]
    mid_ff = mid.groupby(grp).transform(lambda s: s.ffill().shift(1))           # 직전까지의 최근 기준봉
    armed = trig.groupby(grp).transform(lambda s: s.cummax().shift(1)).fillna(False).astype(bool)
    cond = armed & ~b["bull"] & (b["volume"] < b["volume_p"]) & (b["low"] >= b["ma5"])
    i = pick(b, cond, cap=2, cool=3)
    sl = mid_ff.to_numpy()[i] - b["tick"].to_numpy()[i]
    return i, sl, {}, b["close"] < b["ma5"]


def y4_breakout(b, R):
    n10, n30 = max(1, 10 // R), max(1, 30 // R)
    grp = [b["code"], b["date"]]
    rng = (b["high"] / b["low"] - 1).groupby(grp).transform(lambda s: s.rolling(n10, min_periods=1).max())
    level = b["high"].groupby(grp).transform(lambda s: s.shift(1).rolling(n30, min_periods=3).max())
    val2 = b["val"].groupby(grp).transform(lambda s: s.rolling(2, min_periods=1).sum()) if R == 1 else b["val"]
    big = val2 >= 5e7
    cond = (rng >= 0.01) & (b["close"] > level) & b["bull"] & big & (b["ret_p"] > 0)
    i = pick(b, cond, cap=5, cool=max(1, 5 // R))
    sl = level.to_numpy()[i] - b["tick"].to_numpy()[i]                           # 돌파 실패 = 즉시 매도
    return i, sl, {}, (~b["bull"]) & big                                         # 큰 매도 체결


def y5_onecandle(b):
    grp = [b["code"], b["date"]]
    orb = b[b["hm"] < 930].groupby(["code", "date"]).agg(orh=("high", "max"), orl=("low", "min"))
    rng = (b["high"] - b["low"]).where(b["hm"] < 930).groupby(grp).transform("mean")
    b = b.join(orb[["orh", "orl"]], on=["code", "date"])
    after = b["hm"] >= 930
    above = after & (b["close"] > b["orh"])
    first_brk = above & (above.groupby(grp).cumsum() == 1)
    body = (b["close"] - b["open"]) / (b["high"] - b["low"]).replace(0, np.nan)
    bull3 = b["bull"].groupby(grp).transform(lambda s: s.rolling(3, min_periods=3).sum()) == 3
    momentum = first_brk & (((body >= 0.6) & ((b["high"] - b["low"]) >= 1.5 * rng)) | bull3)
    ia = pick(b, momentum & (b["hm"] <= 1430), cap=1)
    sla = b["low"].to_numpy()[ia] - b["tick"].to_numpy()[ia]
    # 리테스트: 모멘텀이 아니었던 돌파 이후, 고가선까지 내려와 지지 → 양봉
    seen = first_brk.groupby(grp).transform(lambda s: s.cummax().shift(1)).fillna(False).astype(bool)
    nomom = (first_brk & ~momentum).groupby(grp).transform("max")
    broke = (b["close"] < b["orh"] * 0.99).groupby(grp).transform(lambda s: s.cummax())
    retest = seen & nomom & ~broke & (b["low"] <= b["orh"] * 1.002) & (b["close"] > b["orh"]) & b["bull"] & \
             (b["hm"] <= 1430)
    ib = pick(b, retest, cap=1)
    slb = np.minimum(b["low"].to_numpy()[ib], b["orh"].to_numpy()[ib]) - b["tick"].to_numpy()[ib]
    return (ia, sla), (ib, slb)


def y7_leader(b):
    """10:00에 거래대금 상위 20 중 가장 많이 오른 종목. 5분마다 상승률 순위 3위 밖이면 대장 상실."""
    t = b[b["tradable"]].copy()
    t["vr"] = t.groupby("dt")["cumval"].rank(ascending=False)
    top = t[t["vr"] <= 20].copy()
    top["gr"] = top.groupby("dt")["ret_p"].rank(ascending=False)
    at = top[top["hm"] == 955]                                                   # 09:55 봉 종가 = 10:00 판단
    lead = at.loc[at.groupby("date")["ret_p"].idxmax()]
    lead = lead[lead["ret_p"] >= 0.05]
    entries = lead.index.to_numpy()
    gr = top["gr"].reindex(b.index)
    lost = pd.Series(False, index=b.index)
    for i in entries:
        c, d = b.at[i, "code"], b.at[i, "date"]
        sel = (b["code"] == c) & (b["date"] == d) & (b["hm"] >= 1000)
        lost |= sel & ~(gr <= 3)
    return entries, lost


# ── 실행 ────────────────────────────────────────────────────────────────

def boot_ci(tr, dates, n=3000, seed=0):
    s = pd.DataFrame({"d": dates, "x": tr["net"].to_numpy()}).groupby("d")["x"].agg(["sum", "size"])
    if len(s) < 3:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(s), (n, len(s)))
    bs = s["sum"].to_numpy()[k].sum(1) / s["size"].to_numpy()[k].sum(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5), (bs <= 0).mean()


def record(rows, keep, tier, name, exit_name, tr, base, bm):
    if tr is None or len(tr) == 0:
        rows.append({"tier": tier, "strategy": name, "exit": exit_name, "n": 0})
        return
    dates = base["date"].iloc[tr["i"]].to_numpy()
    s = summarize(tr, pd.Series(dates))
    lo, hi, p0 = boot_ci(tr, dates)
    fin, nt = sim_100k(tr, base, bm)
    s.update({"tier": tier, "strategy": name, "exit": exit_name, "ci_lo": lo, "ci_hi": hi, "p_le0": p0,
              "sim_final": round(fin), "sim_trades": nt})
    rows.append(s)
    keep[(tier, name, exit_name)] = tr


def run_tier(tier, uni):
    t0 = time.time()
    base, bm = base_panel(tier, uni)
    book = Book(base.assign(p_close=base["p_close"].fillna(np.inf)), last_entry_hm=1500)
    b1 = aggregate(base, bm, bm)                       # base 해상도
    b3 = aggregate(base, 3, bm) if bm == 1 else b1     # 5분봉 층에는 3분봉이 없다 → 5분봉으로 대신
    b5 = aggregate(base, 5, bm) if bm == 1 else b1
    ex1, ex3, ex5 = np.arange(len(b1)) + 1, exec_index(b3, base) if bm == 1 else None, \
        exec_index(b5, base) if bm == 1 else None
    # base 해상도 신호의 다음 봉: 같은 종목일 안에서만
    same = np.r_[(b1["code"].to_numpy()[1:] == b1["code"].to_numpy()[:-1]) &
                 (b1["date"].to_numpy()[1:] == b1["date"].to_numpy()[:-1]), False]
    ex1 = np.where(same, ex1, -1)
    if bm != 1:
        ex3 = ex5 = ex1
    print(f"[{tier}] 패널 {base['date'].nunique()}일 {len(base):,}봉, 매매가능 종목일 "
          f"{base[base.tradable].groupby(['code','date']).ngroups:,} ({time.time()-t0:.0f}s)")
    rows, keep = [], {}
    base_ok = base["tradable"].to_numpy()
    same_base = np.r_[False, (base["code"].to_numpy()[1:] == base["code"].to_numpy()[:-1]) &
                      (base["date"].to_numpy()[1:] == base["date"].to_numpy()[:-1])]

    def go(name, b, ex, sig, sl, flag, rules, flag_is_base=False):
        e = ex[sig]
        m_ = e >= 0
        e, sl = e[m_], np.asarray(sl)[m_]
        v = book.valid_entries(e - 1)                      # valid_entries는 신호 봉을 받는다
        keepm = np.isin(e, v) & base_ok[e]
        e, sl = e[keepm], sl[keepm]
        if flag_is_base:
            # base 봉 j의 종가로 확인한 이탈은 j+1 시가에 판다. 같은 봉 시가에 팔면 룩어헤드다.
            f = np.r_[False, np.asarray(flag)[:-1] & same_base[1:]]
        else:
            f = None if flag is None else flag_to_base(b, flag, base, ex)
        tr = book.run_custom(e, SLIP, sl_px=sl, exit_flag=f, **rules)
        record(rows, keep, tier, name, "영상 규칙", tr, base, bm)
        tr6 = book.run_custom(e, SLIP, sl_pct=0.01, tp_pct=0.01)                  # Y6 시윤식
        record(rows, keep, tier, name, "익절1%/손절1% (시윤식)", tr6, base, bm)
        print(f"  {name}: 진입 {len(e):,}  ({time.time()-t0:.0f}s)")

    i, sl, r, fl = y1_dante(b5)
    go("Y1 주식단테 기준선 눌림(5분)", b5, ex5, i, sl, fl, r)
    i, sl, r, fl = y2_hero(b1, base)
    go("Y2 차트영웅 시가 재돌파", b1, ex1, i, sl, fl.to_numpy(), r, flag_is_base=True)
    i, sl, r, fl = y3_yang(b3, 3 if bm == 1 else 5)
    go("Y3 양매매윤 3분봉 음봉 눌림", b3, ex3, i, sl, fl, r)
    i, sl, r, fl = y4_breakout(b1, bm)
    go("Y4 1분봉 전고점 돌파", b1, ex1, i, sl, fl, r)
    (ia, sla), (ib, slb) = y5_onecandle(b5)
    go("Y5a 슈퍼트레이더 30분봉 모멘텀 돌파", b5, ex5, ia, sla, None, {"tp_R": 2.0})
    go("Y5b 슈퍼트레이더 30분봉 리테스트", b5, ex5, ib, slb, None, {"tp_R": 2.0})
    # Y7 대장주 + 불타기: 1차는 -2% 손절, 2차(+3% 도달 후)는 1차 진입가 손절
    ent, lost = y7_leader(b5)
    e1 = ex5[ent]
    e1 = e1[(e1 >= 0)]
    f = flag_to_base(b5, lost, base, ex5)
    tr1 = book.run_custom(e1, SLIP, sl_pct=0.02, exit_flag=f)
    add = []
    for j, px in zip(tr1["i"], tr1["entry"]):
        z = book.end[j]
        hit = np.flatnonzero(book.C[j:z] >= px * 1.03)
        if len(hit):
            add.append((j + hit[0] + 1, px))
    tr2 = book.run_custom(np.array([a for a, _ in add], dtype=np.int64), SLIP,
                          sl_px=np.array([p for _, p in add]), exit_flag=f) if add else None
    trs = [tr1] + ([tr2] if tr2 is not None and len(tr2) else [])
    record(rows, keep, tier, "Y7 대왕개미 대장주+불타기", "영상 규칙", pd.concat(trs, ignore_index=True), base, bm)
    record(rows, keep, tier, "Y7 대왕개미 대장주+불타기", "익절1%/손절1% (시윤식)",
           book.run_custom(e1, SLIP, sl_pct=0.01, tp_pct=0.01), base, bm)
    print(f"  Y7: 대장주 {len(e1)}일, 불타기 {len(add)}회")
    # 대조군: 무작위(정시) 진입, 같은 매매가능 종목
    rnd = pick(b1, (b1["hm"] % 100 == 0) | (b1["hm"] % 100 == 30), cap=13)
    go("00 무작위(정시) 진입", b1, ex1, rnd, np.full(len(rnd), np.nan), None, {})
    # Y8 상따
    rows += y8_sangtta(tier, base, bm)
    return pd.DataFrame(rows), keep


def y8_sangtta(tier, base, bm):
    """상한가 터치 순간 상한가 매수 → 다음날 시가 매도.

    체결: 상한가에 사자 주문을 내면 먼저 쌓인 잔량 뒤에 선다. 그래서
      보수 — 상한가가 **다시 풀려야**(이후 저가 < 상한가) 체결로 본다. 끝까지 잠기면 미체결.
             잠긴 종목만 좋은 종목이라면, 체결되는 건 풀리는 종목뿐이다(역선택).
      낙관 — 터치하는 순간 무조건 체결(현실에선 불가능한 상한).
    """
    x = base[base["tradable"]].copy()
    lim = round_tick(x["p_close"].to_numpy() * 1.3)
    x["lim"] = lim
    x["touch"] = (x["high"] >= x["lim"]) & (x["hm"] <= 1500)
    t = x[x["touch"]].groupby(["code", "date"]).head(1)
    xs = x.merge(t[["code", "date"]], on=["code", "date"])
    parts = dict(tuple(xs.groupby(["code", "date"])))
    rows = []
    for idx, r in t.iterrows():
        g = parts[(r["code"], r["date"])]
        after = g[g["dt"] > r["dt"]]                    # 터치한 봉의 저가는 상한가 아래가 당연하다
        unlocked = bool(r["close"] < r["lim"]) or bool((after["low"] < r["lim"]).any())
        nxt = r["next_open"]
        if pd.isna(nxt):
            continue
        net = nxt * (1 - FEE - TAX) / (r["lim"] * (1 + FEE)) - 1
        rows.append({"date": r["date"], "code": r["code"], "unlocked": unlocked, "net": net,
                     "gross": nxt / r["lim"] - 1})
    s = pd.DataFrame(rows)
    res = []
    for label, sub in (("보수(풀려야 체결)", s[s["unlocked"]] if len(s) else s), ("낙관(터치 즉시 체결)", s)):
        if len(sub) == 0:
            res.append({"tier": tier, "strategy": "Y8 상한가 따라잡기", "exit": f"다음날 시가 · {label}", "n": 0})
            continue
        net = sub["net"].to_numpy()
        dm = sub.groupby("date")["net"].mean()
        w, l = net[net > 0], net[net <= 0]
        res.append({"tier": tier, "strategy": "Y8 상한가 따라잡기", "exit": f"다음날 시가 · {label}",
                    "n": len(net), "days": len(dm), "win_rate": (net > 0).mean(),
                    "gross_mean": sub["gross"].mean(), "net_mean": net.mean(), "net_median": np.median(net),
                    "avg_win": w.mean() if len(w) else 0, "avg_loss": l.mean() if len(l) else 0,
                    "pos_days": (dm > 0).mean(), "locked_share": 1 - s["unlocked"].mean()})
    print(f"  Y8 상따: 터치 {len(s)}건, 끝까지 잠김 {int((~s['unlocked']).sum()) if len(s) else 0}건")
    return res


def main():
    d = daily_long()
    rows = []
    for tier in ("1m", "5m"):
        if tier == "1m":
            days = sorted(pd.to_datetime([os.path.basename(f)[:8] for f in glob.glob(os.path.join(RAW_M, "*.parquet"))]))
        else:
            b = pd.read_parquet(os.path.join(RAW_H, FIVE), columns=["dt"])
            days = sorted(x for x in b["dt"].dt.tz_localize(None).dt.normalize().unique()
                          if x < pd.Timestamp.now().normalize())
        uni = universe_all(d, days)
        r, _ = run_tier(tier, uni)
        rows.append(r)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(os.path.join(RESULTS, "yt_summary.csv"), index=False, encoding="utf-8-sig")
    print("완료")


if __name__ == "__main__":
    main()
