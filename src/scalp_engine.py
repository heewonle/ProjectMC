# -*- coding: utf-8 -*-
"""스캘핑 엔진 — 신호(봉 i 종가에 판단) → 진입(봉 i+1 시가) → 익절/손절/시간/장마감 청산.

체결 모델 (본 연구 §2.3·§3의 교훈을 그대로 따른다)
  진입      : 신호 다음 봉 시가 + 슬리피지(시장가). 신호 봉 안에서 사는 일은 없다(함정 3 룩어헤드 차단).
  익절      : 지정가. 목표가를 **1틱 넘어서 거래**돼야 체결로 본다(대기열 뒤에 선다는 가정).
  손절      : 스톱 시장가. 목표가 이하로 내려간 봉에서 min(손절가, 그 봉 시가) - 슬리피지.
              진입 봉 자체에는 시가 갭 보정을 쓰지 않는다(함정 2).
  같은 봉에서 익절·손절이 모두 닿으면 **손절 먼저**(봉 안 순서를 모르므로 보수적으로).
  시간청산  : T분째 봉 종가 - 슬리피지.
  장마감    : 15:30 종가 단일가(스프레드 없음, 함정 5). 없으면 15:19 종가 - 슬리피지.
  상한가    : 진입 시가가 상한가(전일종가×1.295 이상)면 매수 불가로 건너뛴다.
  비용      : 수수료 매수·매도 각 0.015%, 증권거래세 0.20%(2026년, 매도 시).

슬리피지 시나리오 (시장가 1회당)
  zero : 0틱 — 세금·수수료만. 스캘핑에 가장 유리한 하한.
  half : 0.5틱 — 기본. 시장가는 반대 호가에 체결되므로 중간가 대비 반 틱.
  one  : 1틱 — 보수. 급등주 호가 공백·지연을 반영.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frictions import tick_size

FEE = 0.00015
TAX = 0.0020
SLIPS = {"zero": 0.0, "half": 0.5, "one": 1.0}


# ── 지표 ────────────────────────────────────────────────────────────────

def add_features(m, bm):
    """m: code,date,dt,open,high,low,close,volume 정렬됨. bm: 봉 길이(분)."""
    m = m.sort_values(["code", "dt"]).reset_index(drop=True)
    n = lambda minutes: max(1, int(round(minutes / bm)))
    g = m.groupby(["code", "date"], sort=False)
    m["k"] = g.cumcount()                                        # 당일 봉 순번
    m["hm"] = m["dt"].dt.hour * 100 + m["dt"].dt.minute
    m["o0"] = g["open"].transform("first")
    m["day_ret"] = m["close"] / m["o0"] - 1                       # 시가 대비
    tp = (m["high"] + m["low"] + m["close"]) / 3
    cv = g["volume"].cumsum()
    m["vwap"] = (tp * m["volume"]).groupby([m["code"], m["date"]]).cumsum() / cv.replace(0, np.nan)
    m["vwap"] = m["vwap"].fillna(m["close"])
    m["hod_prev"] = g["high"].transform(lambda s: s.cummax().shift(1))   # 직전 봉까지의 당일 고가
    m["hod"] = g["high"].cummax()
    m["runup_max"] = m["hod"] / m["o0"] - 1
    # 개장 레인지 (첫 5분)
    k_or = n(5)
    orh = m[m["k"] < k_or].groupby(["code", "date"])["high"].max().rename("or_high")
    m = m.merge(orh, on=["code", "date"], how="left")
    g = m.groupby(["code", "date"], sort=False)
    # 거래량: 1분 거래량은 누적 스냅샷 차분이라 5분 이상 합산으로만 쓴다
    w5 = n(5)
    m["v5"] = g["volume"].transform(lambda s: s.rolling(w5, min_periods=w5).sum())
    m["v5_base"] = g["v5"].transform(lambda s: s.shift(w5).rolling(n(60), min_periods=n(30)).mean())
    m["ret5"] = g["close"].transform(lambda s: s.pct_change(w5))
    m["ema_f"] = g["close"].transform(lambda s: s.ewm(span=5, adjust=False).mean())
    m["ema_s"] = g["close"].transform(lambda s: s.ewm(span=20, adjust=False).mean())
    d = g["close"].diff()
    up = d.clip(lower=0).groupby([m["code"], m["date"]]).transform(lambda s: s.ewm(alpha=1 / 14, adjust=False).mean())
    dn = (-d).clip(lower=0).groupby([m["code"], m["date"]]).transform(lambda s: s.ewm(alpha=1 / 14, adjust=False).mean())
    m["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    m.loc[m["k"] < 14, "rsi"] = np.nan
    mu = g["close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    sd = g["close"].transform(lambda s: s.rolling(20, min_periods=20).std())
    m["bb_lo"] = mu - 2 * sd
    for c in ("close", "open", "high", "ema_f", "ema_s", "rsi", "bb_lo", "vwap"):
        m[c + "_p"] = g[c].shift(1)
    m["rsi_min5"] = g["rsi"].transform(lambda s: s.rolling(5, min_periods=1).min())
    m["vdev"] = m["close"] / m["vwap"] - 1
    m["above_vwap_30"] = m.groupby(["code", "date"], sort=False)["vdev"].transform(
        lambda s: s.rolling(n(30), min_periods=1).max())
    m["bull"] = m["close"] > m["open"]
    m["bull3"] = m.groupby(["code", "date"], sort=False)["bull"].transform(
        lambda s: s.rolling(3, min_periods=3).sum()) == 3
    m["r1"] = g["close"].pct_change()
    m["r1min3"] = m.groupby(["code", "date"], sort=False)["r1"].transform(lambda s: s.rolling(3, min_periods=3).min())
    return m


# ── 신호 ────────────────────────────────────────────────────────────────
# 각 신호는 (조건 Series, 하루 최대 횟수, 재진입 대기 분) 을 돌려준다.

def strategies(m, bm, gap):
    t = m["hm"]
    after = lambda hhmm: t >= hhmm
    S = {}
    S["01_시초ORB돌파"] = ((m["k"] >= max(1, int(5 / bm))) & (t <= 1030) &
                        (m["close"] > m["or_high"]) & (m["close_p"] <= m["or_high"]), 1, 0)
    first = m["k"] == 0
    S["02_갭상승추격"] = (first & (gap >= 0.03) & m["bull"], 1, 0)
    S["03_갭하락반등"] = (first & (gap <= -0.03) & m["bull"], 1, 0)
    S["04_당일신고가돌파"] = (after(930) & (m["close"] > m["hod_prev"]) & (m["day_ret"] >= 0.03), 3, 15)
    S["05_거래량급증양봉"] = (after(930) & (m["v5"] >= 5 * m["v5_base"]) & (m["ret5"] >= 0.01) &
                          (m["close"] > m["vwap"]), 3, 15)
    S["06_VWAP눌림목"] = (after(930) & (m["day_ret"] >= 0.03) & (m["above_vwap_30"] >= 0.015) &
                        (m["low"] <= m["vwap"] * 1.003) & (m["close"] > m["vwap"]), 3, 15)
    S["07_VWAP이격역추세"] = (after(930) & (m["close"] <= m["vwap"] * 0.97) &
                          (m["close_p"] > m["vwap_p"] * 0.97), 3, 15)
    S["08_EMA골든크로스"] = (after(920) & (m["ema_f"] > m["ema_s"]) & (m["ema_f_p"] <= m["ema_s_p"]) &
                         (m["close"] > m["vwap"]), 5, 10)
    S["09_RSI과매도반등"] = ((m["rsi"] >= 30) & (m["rsi_p"] < 30) & (m["rsi_min5"] <= 25), 3, 15)
    S["10_볼린저하단복귀"] = ((m["close_p"] < m["bb_lo_p"]) & (m["close"] > m["bb_lo"]), 3, 15)
    S["11_급등후첫눌림"] = ((m["runup_max"] >= 0.10) & (m["close"] <= m["hod"] * 0.97) & m["bull"] &
                         (m["close"] > m["high_p"]), 2, 15)
    S["12_3연속양봉추격"] = (after(915) & m["bull3"] & (m["r1min3"] >= 0.002 * bm), 5, 10)
    # 대조군: 신호 없이 정시(매 30분)에 들어간다. 이걸 못 이기면 신호에 내용이 없는 것이다.
    S["00_무작위(정시)진입"] = ((t % 100 == 0) | (t % 100 == 30), 13, 0)
    return S


def pick_entries(m, cond, cap, cool, bm):
    """조건이 참인 봉 중 하루 cap회, 직전 신호로부터 cool분 이내는 무시."""
    idx = np.flatnonzero(cond.fillna(False).to_numpy())
    if len(idx) == 0:
        return idx
    key = (m["code"].to_numpy()[idx], m["date"].to_numpy()[idx])
    k = m["k"].to_numpy()[idx]
    keep, last_key, cnt, last_k = [], None, 0, -10 ** 9
    cool_b = int(np.ceil(cool / bm))
    for j, i in enumerate(idx):
        kk = (key[0][j], key[1][j])
        if kk != last_key:
            last_key, cnt, last_k = kk, 0, -10 ** 9
        if cnt >= cap or k[j] - last_k < max(cool_b, 1):
            continue
        keep.append(i)
        cnt += 1
        last_k = k[j]
    return np.asarray(keep, dtype=np.int64)


# ── 청산 시뮬레이션 (벡터화) ─────────────────────────────────────────────

class Book:
    """전 패널을 연속 배열로 들고, 거래를 묶음 단위로 시뮬레이션한다."""

    def __init__(self, m, last_entry_hm):
        self.O = m["open"].to_numpy(np.float64)
        self.H = m["high"].to_numpy(np.float64)
        self.L = m["low"].to_numpy(np.float64)
        self.C = m["close"].to_numpy(np.float64)
        self.T = m["dt"].to_numpy()
        self.hm = m["hm"].to_numpy()
        grp = (m["code"] + m["date"].dt.strftime("%Y%m%d")).to_numpy()
        new = np.r_[True, grp[1:] != grp[:-1]]
        start = np.flatnonzero(new)
        end = np.r_[start[1:] - 1, len(m) - 1]
        gid = np.cumsum(new) - 1
        self.end = end[gid]                                  # 각 봉이 속한 종목일의 마지막 봉
        self.auc = m["close_auc"].to_numpy(np.float64) if "close_auc" in m else np.full(len(m), np.nan)
        self.plim = m["p_close"].to_numpy(np.float64) * 1.295
        self.last_entry_hm = last_entry_hm
        self.tick = tick_size(self.O)

    def limit_fill(self, sig, limit_px, wait):
        """신호 봉 종가 확인 후 매수 지정가 limit_px를 건다. 다음 wait개 봉 안에 **지정가보다 1틱 아래로
        거래**되면(대기열 뒤라도 확실히 체결) 그 봉에서 지정가에 체결. 반환: (체결 봉, 체결가, 원래 신호 위치)."""
        sig = np.asarray(sig, dtype=np.int64)
        lim = np.asarray(limit_px, float)
        out_j, out_p, out_k = [], [], []
        for n, (i, L) in enumerate(zip(sig, lim)):
            z = min(self.end[i], i + wait)
            for j in range(i + 1, z + 1):
                if self.hm[j] > self.last_entry_hm:
                    break
                if self.L[j] <= L - self.tick[j]:
                    out_j.append(j)
                    out_p.append(min(L, self.O[j]))          # 시가가 이미 지정가 아래면 시가에 체결
                    out_k.append(n)
                    break
        return np.asarray(out_j, dtype=np.int64), np.asarray(out_p), np.asarray(out_k, dtype=np.int64)

    def valid_entries(self, sig):
        e = sig + 1
        ok = (e <= self.end[sig]) & (self.hm[np.minimum(e, len(self.O) - 1)] <= self.last_entry_hm)
        e = e[ok]
        e = e[self.O[e] < self.plim[e]]                      # 상한가 시가는 못 산다
        return e

    def run(self, e, tp, sl, tbars, slip, mode="pct", chunk=4000, ent_px=None):
        """e: 진입 봉 인덱스. tp/sl: 비율(mode=pct) 또는 틱 수(mode=tick). tbars: 시간청산 봉 수(None=장마감).
        ent_px: 지정가 진입처럼 진입가를 따로 줄 때(없으면 진입 봉 시가 + 슬리피지)."""
        out = []
        W = int(tbars) if tbars else int((self.end[e] - e).max() + 1)
        ar = np.arange(W)
        for s in range(0, len(e), chunk):
            ee = e[s:s + chunk]
            tk = self.tick[ee]
            ent = self.O[ee] + slip * tk if ent_px is None else np.asarray(ent_px, float)[s:s + chunk]
            if mode == "pct":
                tp_px, sl_px = ent * (1 + tp), ent * (1 - sl)
            else:
                tp_px, sl_px = ent + tp * tk, ent - sl * tk
            last = np.minimum(self.end[ee], ee + W - 1)        # 창의 마지막 봉
            J = ee[:, None] + ar[None, :]
            valid = J <= last[:, None]
            Jc = np.where(valid, J, last[:, None])
            hit_tp = valid & (self.H[Jc] >= (tp_px + tk)[:, None])
            hit_sl = valid & (self.L[Jc] <= sl_px[:, None])
            BIG = W + 1
            k_tp = np.where(hit_tp.any(1), hit_tp.argmax(1), BIG)
            k_sl = np.where(hit_sl.any(1), hit_sl.argmax(1), BIG)
            k_end = last - ee
            reason = np.where((k_sl <= k_tp) & (k_sl <= k_end), 2, np.where(k_tp <= k_end, 1, 0))
            kx = np.select([reason == 2, reason == 1], [k_sl, k_tp], k_end)
            jx = ee + kx
            px_sl = np.where(kx > 0, np.minimum(sl_px, self.O[jx]), sl_px) - slip * tk
            eod = last == self.end[ee]
            auc = self.auc[jx]
            px_end = np.where(eod & ~np.isnan(auc), auc, self.C[jx] - slip * tk)
            reason = np.where((reason == 0) & eod, 3, reason)             # 3 = 장마감
            px = np.select([reason == 2, reason == 1], [px_sl, tp_px], px_end)
            gross = px / ent - 1
            net = px * (1 - FEE - TAX) / (ent * (1 + FEE)) - 1
            out.append(pd.DataFrame({"i": ee, "entry": ent, "exit": px, "gross": gross, "net": net,
                                     "reason": reason, "hold": kx + 1}))
        return pd.concat(out, ignore_index=True)

    def run_custom(self, e, slip, sl_px=None, sl_pct=None, tp_px=None, tp_pct=None, tp_R=None,
                   exit_flag=None, chunk=2000):
        """영상 규칙용 청산. 손절·익절을 거래별 절대가격으로 받고, 지표 이탈 청산을 지원한다.

        sl_px / tp_px : 거래별 절대가격 배열(NaN = 없음). sl_pct / tp_pct : 진입가 대비 비율.
        tp_R          : 손익비 목표. 익절가 = 진입가 + R × (진입가 - 손절가).
        exit_flag     : 전 패널 봉 단위 bool. 진입 이후 봉 j에서 참이면 **j의 시가**에 판다
                        (직전 봉 종가에서 이탈을 확인하고 다음 봉 시가에 시장가 매도).
        한 봉 안의 순서: 이탈 청산(시가) → 손절 → 익절. 사유 1=익절 2=손절 3=장마감 4=이탈.
        손절가가 진입가 이상인 거래는 성립하지 않으므로 버린다.
        """
        e = np.asarray(e, dtype=np.int64)
        n = len(e)
        full = lambda x: np.full(n, np.nan) if x is None else np.broadcast_to(np.asarray(x, float), (n,)).copy()
        sl_px, tp_px = full(sl_px), full(tp_px)
        out = []
        W = int((self.end[e] - e).max() + 1) if n else 1
        ar = np.arange(W)
        for s in range(0, n, chunk):
            sl_ = slice(s, s + chunk)
            ee = e[sl_]
            tk = self.tick[ee]
            ent = self.O[ee] + slip * tk
            sl = sl_px[sl_] if sl_pct is None else ent * (1 - sl_pct)
            tp = tp_px[sl_]
            if tp_pct is not None:
                tp = ent * (1 + tp_pct)
            if tp_R is not None:
                tp = ent + tp_R * (ent - sl)
            ok = ~(sl >= ent)
            ee, tk, ent, sl, tp = ee[ok], tk[ok], ent[ok], sl[ok], tp[ok]
            if len(ee) == 0:
                continue
            last = self.end[ee]
            J = ee[:, None] + ar[None, :]
            valid = J <= last[:, None]
            Jc = np.where(valid, J, last[:, None])
            BIG = W + 1
            first = lambda M: np.where(M.any(1), M.argmax(1), BIG)
            k_sl = first(valid & (self.L[Jc] <= np.nan_to_num(sl, nan=-1.0)[:, None]))
            k_tp = first(valid & (self.H[Jc] >= (np.nan_to_num(tp, nan=np.inf) + tk)[:, None]))
            if exit_flag is not None:
                F = valid & exit_flag[Jc]
                F[:, 0] = False
                k_fl = first(F)
            else:
                k_fl = np.full(len(ee), BIG)
            k_end = last - ee
            reason = np.select([(k_fl <= k_sl) & (k_fl <= k_tp) & (k_fl <= k_end),
                                (k_sl <= k_tp) & (k_sl <= k_end),
                                k_tp <= k_end], [4, 2, 1], 3)
            kx = np.select([reason == 4, reason == 2, reason == 1], [k_fl, k_sl, k_tp], k_end)
            jx = ee + kx
            px_sl = np.where(kx > 0, np.minimum(sl, self.O[jx]), sl) - slip * tk
            auc = self.auc[jx]
            px_end = np.where(~np.isnan(auc), auc, self.C[jx] - slip * tk)
            px = np.select([reason == 4, reason == 2, reason == 1],
                           [self.O[jx] - slip * tk, px_sl, tp], px_end)
            out.append(pd.DataFrame({"i": ee, "entry": ent, "exit": px, "gross": px / ent - 1,
                                     "net": px * (1 - FEE - TAX) / (ent * (1 + FEE)) - 1,
                                     "reason": reason, "hold": kx + 1}))
        if not out:
            return pd.DataFrame(columns=["i", "entry", "exit", "gross", "net", "reason", "hold"])
        return pd.concat(out, ignore_index=True)
