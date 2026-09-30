# -*- coding: utf-8 -*-
"""보완 조합 설계 10종 — 진단(run_combo_diag)에서 찾은 약점을 하나씩 막는다.

진단 결과(5분봉 59일, 같은 시각 무작위 대비 비용 전 초과수익)
  약점 1  비용 > 엣지      : 유일한 양(+)의 신호 VWAP 이격 역추세도 60분 +0.29% < 왕복 비용 ≈0.35%
  약점 2  보유기간 불일치   : 그 신호의 정보는 30~60분에 정점, 다음날 시가까지 +0.40%로 남는다.
                           그런데 기존 청산은 익절 1%/손절 1% — 정보가 있는 구간과 무관하다
  약점 3  추격 방향         : 추격·돌파·유튜브 신호 전부 음(-)의 정보(t -6 ~ -10). 사면 진다
  약점 4  시간대            : 무작위 진입도 오전(9~10시)은 다음날 시가까지 0%, 오후(11~14시)는 +0.23~0.32%
  약점 5  오버나이트 반전   : 장중 음(-)이던 추격 신호 종목이 종가→다음날 시가는 +0.1~0.45%

설계 (파라미터는 결과를 보기 전에 여기서 고정했다. 튜닝 없음)
  C1 [약점2] VWAP 이격 역추세 → 60분 시간청산, 손절 2%              (익절 없음)
  C2 [약점2+4] C1 + 진입 11:00~14:30만
  C3 [약점1] C1 + 합의 필터: 동시에 볼린저 하단(20,2) 아래
  C4 [약점1] C1 + 지정가 진입(신호 종가 -1틱, 15분 대기) — 스프레드를 내는 대신 받는다
  C5 [약점2+4] VWAP 이격 역추세, 11:00~15:00 진입 → 다음날 시가 매도(손절 없음)
  C6 [약점5] 당일 추격 신호(3연속양봉·신고가·주식단테·양매매윤·1분봉돌파·슈퍼트레이더)가 뜬 종목을
             종가 단일가로 매수 → 다음날 시가 매도. 상한가 잠김은 못 산다
  C7 대조군  매매가능 전 종목 종가 단일가 매수 → 다음날 시가 (C6의 기준선)
  C7b 대조군 무작위(정시) 11:00~14:30 시장가 진입 → 다음날 시가 (C5·C9·C10의 기준선)
  C8 [약점1] 시장 전체 갭하락일(매매가능 종목 갭 중앙값 ≤ -1%) 대형주(전일 거래대금 100위)
             첫 봉 양봉 → 60분 시간청산, 손절 2%
  C9 [약점3] C7b + 추격 회피: 진입 시점 당일 +3% 이상이거나 그날 추격 신호가 이미 뜬 종목 제외
  C10 [약점1+2+3+4 전부] VWAP 이격 역추세, 11:00~15:00, 지정가 진입, 추격 신호 종목 제외 → 다음날 시가

2차 (1차 결과를 본 뒤 추가 — 사후 설계임을 밝힌다)
  1차에서 C10만 기준선 대비 초과분이 유의했다(+0.40%, p=0.0002). 그러나 절대 수익은 +0.09%로 유의하지
  않았다 — 오버나이트 시장 등락이 초과분을 덮는다. 그래서 시장 위험을 지운다.
  C11 C10 + 인버스 ETF 헤지. 같은 시각 같은 금액으로 인버스 ETF를 사서 다음날 시가에 판다.
      코스닥 종목 → KODEX 코스닥150선물인버스(251340), 코스피 종목 → KODEX 인버스(114800). 비율 1:1 고정.
      ETF는 증권거래세가 없다. 자금 절반씩 → 수익률은 (종목 + ETF)/2.
  A1~A6 C10 절제 실험(구성요소를 하나씩 빼거나 바꾼다): 무엇이 초과분을 만드는지 보려는 것이지 튜닝이 아니다.

판정: 일자 부트스트랩 0 이하 확률 < 0.005 (10개 설계 본페로니), 전반·후반 모두 양수.
     롱 온리 개인이 받는 건 **절대 수익**뿐이라 판정은 절대 수익으로 한다. 초과분은 원인 해석용.
     초과분은 두 가지로 낸다 — ex_*: 일별 평균 차이(날짜 동일 가중), sb_*: 같은 5분봉 시장 바스켓 대비
     거래 단위 차이. **ex_*는 거래가 몰린 날과 적은 날을 같게 세서 부풀 수 있다**(C10에서 +0.40% vs +0.17%).
     1분봉 6일은 방향 확인용.
출력: results/combo_summary.csv
"""
import os, sys, glob, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, RAW_H
from scalp_engine import Book, FEE, TAX
from frictions import round_tick
from run_youtube import (daily_long, universe_all, base_panel, aggregate, exec_index, pick, FIVE, SLIP, boot_ci)
from run_combo_diag import add_more, signals

ALPHA = 0.05 / 10
CHASE = ["M1 3연속 양봉 추격", "M2 당일 신고가 돌파", "Y1 주식단테", "Y3 양매매윤", "Y4 1분봉 돌파", "Y5a 슈퍼트레이더"]


def days_for(tier):
    if tier == "1m":
        from run_youtube import RAW_M
        return sorted(pd.to_datetime([os.path.basename(f)[:8] for f in glob.glob(os.path.join(RAW_M, "*.parquet"))]))
    b = pd.read_parquet(os.path.join(RAW_H, FIVE), columns=["dt"])
    return sorted(x for x in b["dt"].dt.tz_localize(None).dt.normalize().unique() if x < pd.Timestamp("2026-09-30"))


def stats(name, tier, net, dates, t_in, t_free, ent, ext, extra=None):
    net, dates = np.asarray(net, float), np.asarray(dates)
    ok = ~np.isnan(net)
    net, dates, t_in, t_free, ent, ext = net[ok], dates[ok], np.asarray(t_in)[ok], np.asarray(t_free)[ok], \
        np.asarray(ent)[ok], np.asarray(ext)[ok]
    row = {"tier": tier, "design": name, "n": len(net)}
    if len(net) == 0:
        return row, None
    tr = pd.DataFrame({"net": net})
    lo, hi, p0 = boot_ci(tr, dates)
    ud = np.sort(np.unique(dates))
    cut = ud[len(ud) // 2]
    dm = pd.Series(net).groupby(dates).mean()
    row.update({"days": len(ud), "win_rate": (net > 0).mean(), "net_mean": net.mean(),
                "ci_lo": lo, "ci_hi": hi, "p_le0": p0, "pos_days": (dm > 0).mean(),
                "net_h1": net[dates < cut].mean(), "net_h2": net[dates >= cut].mean(),
                "sim_final": sim(t_in, t_free, ent, ext)})
    if extra:
        row.update(extra)
    return row, pd.DataFrame({"date": dates, "net": net})


def sim(t_in, t_free, ent, ext, init=100_000):
    """10만원, 한 번에 한 종목, 정수 주, 비어 있을 때만 진입."""
    order = np.argsort(t_in, kind="stable")
    cash, free = float(init), np.datetime64("1970-01-01")
    for j in order:
        if t_in[j] < free:
            continue
        q = int(cash // (ent[j] * (1 + FEE)))
        if q < 1:
            continue
        cash += q * ext[j] * (1 - FEE - TAX) - q * ent[j] * (1 + FEE)
        free = t_free[j]
    return round(cash)


def excess(a, b):
    """설계 a와 기준선 b의 일별 평균 차이 → 일자 부트스트랩."""
    if a is None or b is None:
        return {}
    x = a.groupby("date")["net"].mean().to_frame("a").join(b.groupby("date")["net"].mean().to_frame("b"), how="inner")
    diff = (x["a"] - x["b"]).to_numpy()
    rng = np.random.default_rng(1)
    k = rng.integers(0, len(diff), (5000, len(diff)))
    bs = diff[k].mean(1)
    return {"ex_mean": diff.mean(), "ex_lo": np.percentile(bs, 2.5), "ex_hi": np.percentile(bs, 97.5),
            "ex_p_le0": (bs <= 0).mean()}


ETF = {"KOSDAQ": "251340", "KOSPI": "114800"}


def etf_bars(tier):
    """인버스 ETF 분봉(진입 시각 가격)과 일봉(다음날 시가)."""
    from common import get, INTERIM
    from fetch_multires import fetch
    p = os.path.join(INTERIM, f"combo_etf_{tier}.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    out = []
    for mk, code in ETF.items():
        if tier == "5m":
            f = fetch(code, "KOSPI", "5m")
            f["dt"] = f["dt"].dt.tz_localize(None)
        else:
            j = get(f"https://api.stock.naver.com/chart/domestic/item/{code}/minute",
                    params={"startDateTime": "202609010900", "endDateTime": "202609301600"}).json()
            f = pd.DataFrame(j).rename(columns={"localDateTime": "dt", "openPrice": "open"})
            f["dt"] = pd.to_datetime(f["dt"], format="%Y%m%d%H%M%S")
        f["mk"] = mk
        out.append(f[["dt", "open", "mk"]])
    e = pd.concat(out, ignore_index=True)
    hm = e["dt"].dt.hour * 100 + e["dt"].dt.minute
    e = e[(hm >= 900) & (hm <= 1519)]
    e.to_parquet(p, index=False)
    return e


def etf_daily():
    from common import get
    rows = []
    for mk, code in ETF.items():
        y = get(f"https://query1.finance.yahoo.com/v8/finance/chart/{code}.KS",
                params={"range": "1y", "interval": "1d"}).json()["chart"]["result"][0]
        dt = pd.to_datetime(y["timestamp"], unit="s", utc=True).tz_convert("Asia/Seoul").tz_localize(None).normalize()
        rows.append(pd.DataFrame({"date": dt, "open": y["indicators"]["quote"][0]["open"], "mk": mk}))
    d = pd.concat(rows).dropna().sort_values(["mk", "date"])
    d["next_open"] = d.groupby("mk")["open"].shift(-1)
    return d.set_index(["mk", "date"])["next_open"]


def c11(tier, base, bm, j, p, rows, keep, stats_fn):
    """C10 + 인버스 ETF 1:1 헤지. 자금 절반씩, 정수 주."""
    from common import INTERIM
    from frictions import tick_size
    u = pd.read_csv(os.path.join(INTERIM, "universe.csv"), dtype={"itemCode": str})
    mk = base["code"].map(dict(zip(u["itemCode"], u["market"]))).to_numpy()[j]
    mk = np.where(mk == "KOSDAQ", "KOSDAQ", "KOSPI")
    eb = etf_bars(tier).sort_values("dt")
    t = base["dt"].to_numpy()[j]
    q = pd.DataFrame({"dt": t, "mk": mk, "k": np.arange(len(j))}).sort_values("dt")
    q = pd.merge_asof(q, eb, on="dt", by="mk", direction="forward", tolerance=pd.Timedelta(minutes=10))
    q = q.sort_values("k")
    etf_tick = np.where(q["open"].to_numpy() < 2000, 1.0, 5.0)          # ETF 호가단위
    e_ent = q["open"].to_numpy() + SLIP * etf_tick
    nx = etf_daily().reindex(pd.MultiIndex.from_arrays([mk, base["date"].to_numpy()[j]])).to_numpy()
    s_ent, s_ext = p, base["next_open"].to_numpy()[j]
    # 정수 주: 5만원씩
    rets = []
    for a, b_, c, dd in zip(s_ent, s_ext, e_ent, nx):
        if np.isnan(b_) or np.isnan(c) or np.isnan(dd):
            rets.append(np.nan)
            continue
        qs, qe = int(50000 // (a * (1 + FEE))), int(50000 // (c * (1 + FEE)))
        if qs < 1:
            rets.append(np.nan)
            continue
        pnl = qs * (b_ * (1 - FEE - TAX) - a * (1 + FEE)) + qe * (dd * (1 - FEE) - c * (1 + FEE))  # ETF 거래세 없음
        rets.append(pnl / 100000)
    rets = np.asarray(rets)
    dates = base["date"].to_numpy()[j]
    tin = t
    tfree = base["next_date"].to_numpy()[j] + np.timedelta64(9 * 60 + 1, "m")
    # 10만원 시뮬레이션용으로 '진입가/청산가'를 수익률로 표현 (1 → 1+r)
    r, dd = stats_fn("C11 C10 + 인버스 ETF 헤지 (자금 1/2씩)", tier, rets, dates, tin, tfree,
                     np.ones(len(rets)), (1 + FEE) * (1 + rets) / (1 - FEE - TAX))   # sim에서 정확히 r만큼 늘도록
    etf_only = np.where(np.isnan(nx), np.nan, nx * (1 - FEE) / (e_ent * (1 + FEE)) - 1)
    r["etf_leg_mean"] = np.nanmean(etf_only)
    rows.append(r)
    keep["C11"] = dd


def run_tier(tier):
    t0 = time.time()
    d = daily_long()
    uni = universe_all(d, days_for(tier))
    base, bm = base_panel(tier, uni)
    book = Book(base.assign(p_close=base["p_close"].fillna(np.inf)), last_entry_hm=1500)
    b = add_more(aggregate(base, 5, bm))
    if bm == 5:
        same = np.r_[(b["code"].to_numpy()[1:] == b["code"].to_numpy()[:-1]) &
                     (b["date"].to_numpy()[1:] == b["date"].to_numpy()[:-1]), False]
        ex = np.where(same, np.arange(len(b)) + 1, -1)
    else:
        ex = exec_index(b, base)
    S = signals(b, base, 5)
    print(f"[{tier}] 준비 {time.time()-t0:.0f}s")
    rows, keep = [], {}
    T = base["dt"].to_numpy()
    nb = 60 // bm

    def entries(sig):
        e = ex[sig]
        m = e >= 0
        sig, e = sig[m], e[m]
        m = np.isin(e, book.valid_entries(e - 1)) & base["tradable"].to_numpy()[e]
        return sig[m], e[m]

    def intraday(name, sig, key=None, limit=False):
        sig, e = entries(sig)
        if len(e) == 0:
            rows.append({"tier": tier, "design": name, "n": 0})
            keep[key or name] = None
            return
        if limit:
            # 지정가: 신호 봉 종가 -1틱, 15분 대기. 체결 봉부터 청산 규칙을 적용한다
            cpx = b["close"].to_numpy()[sig]
            lim = cpx - b["tick"].to_numpy()[sig]
            j, p, k = book.limit_fill(e - 1, lim, wait=15 // bm)
            tr = book.run(j, 10.0, 0.02, nb, SLIP, ent_px=p)
        else:
            tr = book.run(e, 10.0, 0.02, nb, SLIP)
        tin = T[tr["i"]]
        tfree = tin + (tr["hold"].to_numpy() * bm).astype("timedelta64[m]")
        r, dd = stats(name, tier, tr["net"], base["date"].to_numpy()[tr["i"]], tin, tfree, tr["entry"], tr["exit"],
                      {"fill_rate": len(tr) / max(len(e), 1)} if limit else None)
        rows.append(r)
        keep[key or name] = dd

    # 같은 5분봉에 매매가능 전 종목을 샀다면(비용 전): 다음날 시가까지 / 당일 종가까지
    O_ = base["open"].to_numpy()
    bask_next = (base["next_open"] / base["open"] - 1).where(base["tradable"]).groupby(base["dt"]).mean()
    bask_close = (base["close_auc"] / base["open"] - 1).where(base["tradable"]).groupby(base["dt"]).mean()

    def same_bar(e, px_out, bask):
        """거래 단위로 '같은 봉 시장 바스켓' 대비 초과분(비용 전). 일자 부트스트랩(거래 가중)."""
        g = px_out / O_[e] - 1
        m = bask.reindex(T[e]).to_numpy()
        ok = ~np.isnan(g) & ~np.isnan(m)
        x = pd.DataFrame({"d": base["date"].to_numpy()[e][ok], "x": (g - m)[ok]}).groupby("d")["x"].agg(["sum", "size"])
        if len(x) < 3:
            return {}
        k = np.random.default_rng(2).integers(0, len(x), (5000, len(x)))
        bs = x["sum"].to_numpy()[k].sum(1) / x["size"].to_numpy()[k].sum(1)
        return {"sb_mean": x["sum"].sum() / x["size"].sum(), "sb_lo": np.percentile(bs, 2.5),
                "sb_hi": np.percentile(bs, 97.5), "sb_p_le0": (bs <= 0).mean()}

    def overnight(name, e, ent, key=None):
        """진입가 ent(배열) → 다음날 시가(동시호가, 스프레드 없음)."""
        nx = base["next_open"].to_numpy()[e]
        net = nx * (1 - FEE - TAX) / (ent * (1 + FEE)) - 1
        tin = T[e]
        nd = base["next_date"].to_numpy()[e]
        tfree = nd + np.timedelta64(9 * 60 + 1, "m")
        r, dd = stats(name, tier, net, base["date"].to_numpy()[e], tin, tfree, ent, nx)
        r.update(same_bar(e, nx, bask_next))
        rows.append(r)
        keep[key or name] = dd
        return dd

    hm = b["hm"]
    R1 = S["R1 VWAP 이격 역추세"]
    # R1 원형: 앞 문서의 청산(익절 1% / 손절 1% / 60분)
    sR, eR = entries(R1)
    trR = book.run(eR, 0.01, 0.01, nb, SLIP)
    tin = T[trR["i"]]
    r, dd = stats("R1 원형 (익절1%/손절1%/60분)", tier, trR["net"], base["date"].to_numpy()[trR["i"]], tin,
                  tin + (trR["hold"].to_numpy() * bm).astype("timedelta64[m]"), trR["entry"], trR["exit"])
    rows.append(r)
    keep["R1"] = dd
    intraday("C1 VWAP 역추세 · 60분 청산 · 손절2%", R1, key="C1")
    intraday("C2 C1 + 11:00~14:30 진입", R1[(hm.to_numpy()[R1] >= 1100) & (hm.to_numpy()[R1] <= 1430)], key="C2")
    below_bb = (b["close"] < b["bb_lo"]).to_numpy()
    intraday("C3 C1 + 볼린저 하단 합의", R1[below_bb[R1]], key="C3")
    intraday("C4 C1 + 지정가 진입", R1, key="C4", limit=True)

    # 추격 신호가 그날 이미 뜬 종목일 (신호 봉 시각 기준 누적)
    chase_flag = np.zeros(len(b), dtype=bool)
    for n in CHASE:
        chase_flag[S[n]] = True
    chase_seen = pd.Series(chase_flag).groupby([b["code"], b["date"]]).cummax().to_numpy()
    chase_day = pd.Series(chase_flag).groupby([b["code"], b["date"]]).transform("max").to_numpy()

    pm = (hm.to_numpy()[R1] >= 1100) & (hm.to_numpy()[R1] <= 1500)
    s5, e5 = entries(R1[pm])
    from frictions import tick_size
    tick_b = tick_size(base["open"].to_numpy())
    C5 = overnight("C5 VWAP 역추세 오후 → 다음날 시가", e5, base["open"].to_numpy()[e5] + SLIP * tick_b[e5], key="C5")

    # C6 / C7: 종가 단일가 매수 (마지막 봉 인덱스를 대표로 쓴다)
    last = base.groupby(["code", "date"]).tail(1)
    last = last[last["tradable"] & last["close_auc"].notna()]
    lim = round_tick(last["p_close"].to_numpy() * 1.3)
    last = last[last["close_auc"].to_numpy() < lim]                     # 상한가 잠김은 못 산다
    cd = pd.MultiIndex.from_frame(b.loc[chase_day, ["code", "date"]].drop_duplicates())
    is_ch = pd.MultiIndex.from_frame(last[["code", "date"]]).isin(cd)
    C7 = overnight("C7 대조군: 전 종목 종가 매수 → 다음날 시가", last.index.to_numpy(), last["close_auc"].to_numpy(), key="C7")
    lc = last[is_ch]
    C6 = overnight("C6 추격 신호 종목 종가 매수 → 다음날 시가", lc.index.to_numpy(), lc["close_auc"].to_numpy(), key="C6")

    rnd = S["00 무작위"]
    rpm = rnd[(hm.to_numpy()[rnd] >= 1100) & (hm.to_numpy()[rnd] <= 1430)]
    sr, er = entries(rpm)
    C7b = overnight("C7b 대조군: 무작위 오후 진입 → 다음날 시가", er, base["open"].to_numpy()[er] + SLIP * tick_b[er], key="C7b")
    avoid = (b["day_ret"].to_numpy()[sr] < 0.03) & ~chase_seen[sr]
    C9 = overnight("C9 C7b + 추격 회피", er[avoid], base["open"].to_numpy()[er[avoid]] + SLIP * tick_b[er[avoid]], key="C9")

    # C8 시장 갭하락일 대형주
    first = b[(b["k"] == 0) & b["tradable"]]
    mgap = first.groupby("date")["gap"].median()
    gd = set(mgap[mgap <= -0.01].index)
    c8 = first[first["date"].isin(gd) & first["liquid"].fillna(False).astype(bool) & first["bull"]].index.to_numpy()
    intraday("C8 시장 갭하락일 대형주 첫 양봉 · 60분", c8, key="C8")

    # C10 전부 결합 + 절제 실험
    def c10(label, key, thr=0.97, win=(1100, 1500), limit=True, avoid=True, exit_="next"):
        cond = (b["hm"] >= 930) & (b["close"] <= b["vwap"] * thr) & (b["close_p"] > b["vwap_p"] * thr)
        sg = pick(b, cond, cap=3, cool=3)
        hmv = b["hm"].to_numpy()[sg]
        sg = sg[(hmv >= win[0]) & (hmv <= win[1])]
        if avoid:
            sg = sg[~chase_seen[sg]]
        sg, ee = entries(sg)
        if limit:
            jj, pp, kk = book.limit_fill(ee - 1, b["close"].to_numpy()[sg] - b["tick"].to_numpy()[sg], wait=15 // bm)
            okk = base["tradable"].to_numpy()[jj]
            jj, pp = jj[okk], pp[okk]
        else:
            jj, pp = ee, base["open"].to_numpy()[ee] + SLIP * tick_b[ee]
        if exit_ == "next":
            overnight(label, jj, pp, key=key)
        else:                                            # 당일 종가 단일가 청산
            ca = base["close_auc"].to_numpy()[jj]
            net = ca * (1 - FEE - TAX) / (pp * (1 + FEE)) - 1
            r, dd = stats(label, tier, net, base["date"].to_numpy()[jj], T[jj],
                          base["date"].to_numpy()[jj] + np.timedelta64(15 * 60 + 31, "m"), pp, ca)
            r.update(same_bar(jj, ca, bask_close))
            rows.append(r)
            keep[key] = dd
        if limit:
            rows[-1]["fill_rate"] = len(jj) / max(len(ee), 1)
        return jj, pp

    j10, p10 = c10("C10 전부 결합(역추세·오후·지정가·추격회피 → 다음날 시가)", "C10")
    c10("A1 C10 - 지정가(시장가 진입)", "A1", limit=False)
    c10("A2 C10 - 추격회피", "A2", avoid=False)
    c10("A3 C10 - 오후 제한(09:30~15:00)", "A3", win=(930, 1500))
    c10("A4 C10 이격 -2%", "A4", thr=0.98)
    c10("A5 C10 이격 -4%", "A5", thr=0.96)
    c10("A6 C10 당일 종가 청산(오버나이트 없음)", "A6", exit_="close")
    c11(tier, base, bm, j10, p10, rows, keep, stats)

    # 기준선 대비 초과분
    pairs = {"C1": "R1", "C2": "C1", "C3": "C1", "C4": "C1", "C5": "C7b", "C6": "C7", "C9": "C7b", "C10": "C7b",
             "A1": "C7b", "A2": "C7b", "A3": "C7b", "A4": "C7b", "A5": "C7b", "A6": "C7b", "C11": "C7b"}
    for r in rows:
        key = r["design"].split(" ")[0]
        if key in pairs:
            r.update({"baseline": pairs[key], **excess(keep.get(key), keep.get(pairs[key]))})
    print(f"[{tier}] 완료 {time.time()-t0:.0f}s, 시장 갭하락일 {len(gd)}일")
    return pd.DataFrame(rows)


def main():
    out = pd.concat([run_tier("5m"), run_tier("1m")], ignore_index=True)
    out["pass"] = (out["p_le0"] < ALPHA) & (out["net_h1"] > 0) & (out["net_h2"] > 0)
    out.to_csv(os.path.join(RESULTS, "combo_summary.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 260)
    c = ["tier", "design", "n", "days", "win_rate", "net_mean", "ci_lo", "ci_hi", "p_le0", "net_h1", "net_h2",
         "ex_mean", "ex_lo", "ex_hi", "sim_final", "pass"]
    print(out[[x for x in c if x in out]].round(4).to_string())


if __name__ == "__main__":
    main()
