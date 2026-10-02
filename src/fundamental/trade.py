# -*- coding: utf-8 -*-
"""펀더멘털 모델 자동매매 — 토스증권 Open API (src/autotrade 의 클라이언트·안전장치 재사용).

모델 (FUNDAMENTAL.md §6, 검증: results/fundamental/ops_spec.csv)
  · 종목: 안정성(B)+성장성(C)+저평가(D) 합산 상위 N, 동일가중
  · 명단 교체: 분기 — 새 보고서가 반영되는 달(4·5·8·11월)의 마지막 거래일 종가
  · 국면: 매월 마지막 거래일, 코스피 < 200일선이면 주식 비중 50%
  · 체결: 15:20~15:28 시장가 DAY 주문 = 종가 단일가 참여 (토스 국내 CLS 없음 — AUTOTRADE.md)

작업
  pick       목표 명단 계산·저장 (언제든, 주문 없음)
  rebalance  월 마지막 거래일 15:20~15:28 에만. 명단·국면에 맞춰 주문
  reconcile  체결 확인 → 보유 갱신
  status     보유·목표·국면

안전장치 (src/autotrade 와 같다)
  · TRADE_MODE dry(기본)/small(주문마다 1주)/live,  results/autotrade/STOP 이 있으면 정지
  · **이 봇이 산 수량만 판다** (fund_state.json). 기존 보유·코어-위성 봇 포지션은 건드리지 않는다
  · 1회 주문 상한 MAX_ORDER_KRW, 운용 상한 FUND_CAPITAL_CAP
  · clientOrderId = 날짜-fund-종목-방향 → 재실행해도 두 번 주문하지 않는다
  · 동시호가 중 매도 대금은 아직 매수가능금액이 아니다 → 매수는 현재 매수가능금액 안에서만,
    모자라면 비례 축소하고 'deferred' 로 남긴다(다음 달 재조정 때 채워진다)

환경변수(.env): FUND_CAPITAL_CAP(기본 1,000,000), FUND_N(기본 20), FUND_REGIME(1), FUND_MONTHS(4,5,8,11),
               FUND_INDEX_WEIGHT(0.6), FUND_INDEX_SYMBOL(278530 KODEX 200TR), FUND_INDEX_BAND(0.10)
"""
import os, sys, json, math, datetime as _dt, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
for p in (SRC, os.path.join(SRC, "autotrade"), os.path.join(SRC, "live")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np, pandas as pd                                   # noqa: E402
import config as C                                                 # noqa: E402  (src/autotrade/config.py)
import krx_calendar as cal                                         # noqa: E402
from toss import Toss, TossError, KST                              # noqa: E402

STATE = os.path.join(C.STATE_DIR, "fund_state.json")
LEDGER = os.path.join(C.STATE_DIR, "fund_ledger.jsonl")
CAP = int(os.environ.get("FUND_CAPITAL_CAP", "1000000"))
N = int(os.environ.get("FUND_N", "20"))
REGIME = os.environ.get("FUND_REGIME", "1") == "1"
MONTHS = {int(x) for x in os.environ.get("FUND_MONTHS", "4,5,8,11").split(",")}
# 지수 혼합 (MIX.md): 자금의 60% 를 지수 ETF 로, 비중이 ±10%p 벗어날 때만 맞춘다.
# 국면 관리(50%)는 종목 몫에만 건다 — 검증한 구성 그대로.
INDEX_W = float(os.environ.get("FUND_INDEX_WEIGHT", "0.6"))
INDEX_SYM = os.environ.get("FUND_INDEX_SYMBOL", "278530")       # KODEX 200TR
INDEX_BAND = float(os.environ.get("FUND_INDEX_BAND", "0.10"))
WINDOW = ((15, 20), (15, 28))
REBAL_BAND = 0.25          # 비중 차이가 목표의 25% 미만이면 거래하지 않는다(잔거래 비용 방지)


def now():
    return _dt.datetime.now(KST)


def log(event, **kw):
    rec = {"ts": now().isoformat(timespec="seconds"), "mode": C.MODE, "event": event, **kw}
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    print(json.dumps(rec, ensure_ascii=False, default=str))


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE, encoding="utf-8"))
    return {"positions": {}, "list": [], "list_ym": None, "orders": []}


def save_state(st):
    tmp = STATE + ".tmp"
    json.dump(st, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, STATE)


def last_trading_day_of_month(d):
    nxt = cal.next_trading_day(d)
    return cal.is_trading_day(d) and nxt.month != d.month


# ── 목표 명단 ────────────────────────────────────────────────────────

def targets(n=N, naver_mcap=True):
    """최신 패널 → BCD 합산 상위 n. 시가총액은 네이버 실제값으로 덮어쓴다(추정 주식수보다 정확)."""
    import study, panel as P
    df = pd.read_parquet(os.path.join(study.INTERIM, "fund_panel.parquet"))
    latest = df["ym"].max()
    cur = df[df["ym"] == latest].copy()
    if naver_mcap:
        try:
            from validate_mcap import naver_mcap as nm
            m = nm().set_index("code")
            px_ratio = m["nv_close"].reindex(cur["code"]).values / cur["px"].values
            real = m["nv_mcap"].reindex(cur["code"]).values
            ok = np.isfinite(real)
            # 패널 가격일과 오늘 가격이 다르므로 같은 날 기준으로 맞춘다: mcap(패널일) = 실제 mcap / 가격비
            cur.loc[ok, "mcap"] = real[ok] / px_ratio[ok]
            P.value_ratios(cur)
            log("mcap-override", replaced=int(ok.sum()), total=len(cur))
        except Exception as e:
            log("mcap-override-failed", error=repr(e))
    df = pd.concat([df[df["ym"] != latest], cur])
    p = study.load(live=True, panel=df)
    p["BCD"] = p[["LB", "LC", "LD"]].mean(axis=1)
    p = p.sort_values("BCD", ascending=False)
    cols = ["code", "name", "market", "sector", "BCD", "LB", "LC", "LD", "px", "mcap", "ep", "bp", "roe", "rev_g"]
    return p[cols].head(n).reset_index(drop=True), p["date"].max()


def kospi_regime():
    """True = 코스피가 200일선 위(정상), False = 아래(주식 50%)."""
    from benchmarks import index_series
    s = index_series("KOSPI", start=(now() - _dt.timedelta(days=420)).strftime("%Y%m%d"))
    ma = s.rolling(200, min_periods=150).mean()
    return bool(s.iloc[-1] >= ma.iloc[-1]), float(s.iloc[-1]), float(ma.iloc[-1])


# ── 주문 계획 (순수 함수 — selftest 대상) ─────────────────────────────

def plan_orders(target_codes, held, prices, capital, exposure, buying_power, band=REBAL_BAND):
    """held: {code: 이 봇이 산 수량}. 반환: (매도 [(code, qty)], 매수 [(code, qty)], 메모)."""
    n = len(target_codes)
    per = capital * exposure / n if n else 0
    want = {}
    for c in target_codes:
        px = prices.get(c)
        if px and px > 0:
            want[c] = int(per // px)
    sells, buys = [], []
    for c, q in held.items():
        w = want.get(c, 0)
        if q > w:
            # 명단에서 빠졌으면 전량, 남아 있으면 띠(band)를 넘을 때만 줄인다
            if c not in want or (q - w) * prices.get(c, 0) > band * per:
                sells.append((c, q - w))
    for c, w in want.items():
        q = held.get(c, 0)
        if w > q and (q == 0 or (w - q) * prices[c] > band * per):
            buys.append((c, w - q))
    buys, memo = scale_buys(buys, prices, buying_power)
    memo["per_stock"] = per
    return sells, buys, memo


def scale_buys(buys, prices, buying_power):
    """매수 합계가 매수가능금액을 넘으면 비례 축소(동시호가 중 매도 대금은 아직 쓸 수 없다)."""
    need = sum(q * prices[c] for c, q in buys)
    memo = {"need": need, "buying_power": buying_power, "scaled": 1.0}
    if need > buying_power > 0:
        k = buying_power / need
        buys = [(c, int(q * k)) for c, q in buys]
        memo["scaled"] = k
    return [(c, q) for c, q in buys if q >= 1], memo


def plan_index(held_q, price, capital, w, band=INDEX_BAND):
    """지수 ETF 몫: 현재 비중이 목표에서 band 넘게 벗어나면 (방향, 수량), 아니면 None."""
    if not price or price <= 0 or capital <= 0:
        return None
    cur = held_q * price / capital
    if abs(cur - w) <= band and not (w > 0 and held_q == 0):
        return None
    want = int(capital * w // price)
    if want > held_q:
        return ("BUY", want - held_q)
    if want < held_q:
        return ("SELL", held_q - want)
    return None


# ── 중개 ─────────────────────────────────────────────────────────────

class Broker:
    def __init__(self):
        self.t = None
        if C.has_credentials():
            self.t = Toss(C.CLIENT_ID, C.CLIENT_SECRET, C.ACCOUNT_SEQ, C.TOKEN_PATH)
            if self.t.account_seq is None:
                acc = [a for a in self.t.accounts() if a.get("accountType") == "BROKERAGE"]
                if len(acc) != 1:
                    raise RuntimeError(f"종합매매 계좌가 {len(acc)}개 — .env 에 TOSS_ACCOUNT_SEQ 지정")
                self.t.account_seq = acc[0]["accountSeq"]
        self.live = C.MODE in ("small", "live") and self.t is not None
        if C.MODE in ("small", "live") and self.t is None:
            raise RuntimeError(f"TRADE_MODE={C.MODE} 인데 API 키가 없다")

    def prices(self, codes, fallback):
        if self.t is None:
            return dict(fallback)
        got = self.t.prices(list(codes))
        return {c: got.get(c, fallback.get(c)) for c in codes}

    def buying_power(self):
        if self.t is None:
            return CAP
        if not self.live:
            # dry: 계획 금액으로 '냈을 주문'을 만든다(예수금 0 계좌에서 기록이 비지 않게). 실제 잔고는 로그에만.
            try:
                log("dry-capital", planned=CAP, real_buying_power=self.t.buying_power_krw())
            except Exception:
                pass
            return CAP
        return self.t.buying_power_krw()

    def sellable(self, code, want):
        return want if self.t is None else min(want, self.t.sellable(code))

    def place(self, st, code, side, qty, ref, today):
        if C.MODE == "small":
            qty = min(qty, 1)
        if qty < 1:
            return None
        if qty * (ref or 0) > C.MAX_ORDER_KRW:
            log("blocked-max-order", code=code, side=side, qty=qty, est=qty * ref)
            return None
        coid = f"{today:%Y%m%d}-fund-{code}-{side}"[:36]
        if any(o["client_order_id"] == coid for o in st["orders"]):
            log("skip-duplicate", client_order_id=coid)          # 재실행 — 이미 낸 주문
            return None
        rec = {"date": str(today), "code": code, "side": side, "qty": int(qty), "ref_price": ref,
               "client_order_id": coid, "status": "PENDING", "order_id": None}
        if self.live:
            try:
                rec["order_id"] = self.t.place(code, side, qty, "MARKET", "DAY", client_order_id=coid)["orderId"]
            except TossError as e:
                rec["status"], rec["error"] = "REJECTED", str(e)
        else:
            rec["status"], rec["filled_qty"] = "SIMULATED", int(qty)
        st["orders"].append(rec)
        log("order", **rec)
        return rec


# ── 작업 ─────────────────────────────────────────────────────────────

def job_pick(b, st, today):
    t, asof = targets(max(N, 1))
    out = os.path.join(C.STATE_DIR, f"fund_targets_{today:%Y%m%d}.csv")
    t.to_csv(out, index=False, encoding="utf-8-sig")
    log("pick", asof=str(asof.date()), n=len(t), file=out, top5=t["name"].head(5).tolist())
    return t


def job_rebalance(b, st, today):
    ym = f"{today:%Y-%m}"
    if today.month in MONTHS or not st["list"]:
        t, asof = targets(N)
        if (pd.Timestamp(today) - asof).days > 5:
            log("stale-panel", asof=str(asof.date()))
            return
        st["list"], st["list_ym"] = t["code"].tolist(), ym
        log("new-list", ym=ym, codes=st["list"], names=t["name"].tolist())
    ok, k, ma = kospi_regime() if REGIME else (True, None, None)
    exposure = 1.0 if ok else 0.5
    log("regime", kospi=k, ma200=ma, exposure=exposure)
    held_all = {c: q for c, q in st["positions"].items() if q > 0}
    held_idx = held_all.get(INDEX_SYM, 0)
    held = {c: q for c, q in held_all.items() if c != INDEX_SYM}
    codes = sorted(set(held) | set(st["list"]) | ({INDEX_SYM} if INDEX_W > 0 else set()))
    panel_px = {}
    try:
        import study
        df = pd.read_parquet(os.path.join(study.INTERIM, "fund_panel.parquet"), columns=["code", "ym", "px_actual"])
        df = df[df["ym"] == df["ym"].max()]
        panel_px = dict(zip(df["code"], df["px_actual"]))
    except Exception:
        pass
    if INDEX_W > 0 and INDEX_SYM not in panel_px:
        try:
            from benchmarks import index_series             # siseJson 은 ETF 도 준다(키 없는 대체 가격)
            panel_px[INDEX_SYM] = float(index_series(INDEX_SYM, start=(now() - _dt.timedelta(days=10)).strftime("%Y%m%d")).iloc[-1])
        except Exception:
            pass
    prices = b.prices(codes, panel_px)
    hold_val = sum(q * (prices.get(c) or 0) for c, q in held_all.items())
    bp = b.buying_power()
    capital = min(CAP, hold_val + bp)
    sells, buys, memo = plan_orders(st["list"], held, prices, capital * (1 - INDEX_W), exposure, float("inf"))
    ix = plan_index(held_idx, prices.get(INDEX_SYM), capital, INDEX_W) if INDEX_W > 0 else None
    if ix and ix[0] == "SELL":
        sells.append((INDEX_SYM, ix[1]))
    elif ix:
        buys.append((INDEX_SYM, ix[1]))
    buys, m2 = scale_buys(buys, prices, bp)
    memo.update(m2)
    log("plan", capital=capital, held_value=hold_val, index_weight=INDEX_W, index_order=ix, **memo,
        sells=sells, buys=buys)
    for c, q in sells:
        q = b.sellable(c, min(q, held_all.get(c, 0)))      # 이 봇이 산 수량 이내
        b.place(st, c, "SELL", q, prices.get(c), today)
    for c, q in buys:
        b.place(st, c, "BUY", q, prices.get(c), today)
    if memo["scaled"] < 1:
        log("deferred-buys", scaled=memo["scaled"], note="매도 대금은 결제 후 다음 재조정에 반영")


def job_reconcile(b, st, today):
    for o in st["orders"]:
        if o.get("applied"):
            continue
        if o["status"] == "SIMULATED":
            f = o["filled_qty"]
        elif o.get("order_id") and b.t is not None:
            r = b.t.order(o["order_id"])
            o["status"] = r.get("status", o["status"])
            f = int(float(r.get("filledQuantity") or 0))
            o["filled_qty"], o["avg_price"] = f, r.get("averageFilledPrice")
            if o["status"] not in ("FILLED", "CANCELED", "CANCELLED", "EXPIRED", "REJECTED"):
                continue                                     # 아직 진행 중
        else:
            o["applied"] = True
            continue
        sign = 1 if o["side"] == "BUY" else -1
        st["positions"][o["code"]] = max(0, st["positions"].get(o["code"], 0) + sign * f)
        o["applied"] = True
        log("fill", code=o["code"], side=o["side"], qty=f, status=o["status"], avg=o.get("avg_price"))
    st["positions"] = {c: q for c, q in st["positions"].items() if q > 0}


def job_status(b, st, today):
    log("status", mode=C.MODE, cap=CAP, n=N, months=sorted(MONTHS), regime=REGIME,
        credentials=C.has_credentials(), positions=st["positions"], list_ym=st["list_ym"],
        last_trading_day=last_trading_day_of_month(today))


JOBS = {"pick": job_pick, "rebalance": job_rebalance, "reconcile": job_reconcile, "status": job_status}


def guard(job, today, force):
    if os.path.exists(C.KILL_FILE) and job in ("rebalance",):
        log("halted-by-stop-file", job=job)
        return False
    if job != "rebalance":
        return True
    if force:
        if C.MODE != "dry":
            raise RuntimeError("--force 는 dry 모드에서만")
        return True
    if not last_trading_day_of_month(today):
        log("not-month-end", date=str(today))
        return False
    (h1, m1), (h2, m2) = WINDOW
    t = now()
    if not ((h1, m1) <= (t.hour, t.minute) <= (h2, m2)):
        log("outside-window", now=t.isoformat(timespec="seconds"))
        return False
    return True


def main(argv):
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in argv if not a.startswith("--")]
    job = args[0] if args else "status"
    force = "--force" in argv
    today = now().date()
    try:
        if not guard(job, today, force):
            return 0
        b = Broker()
        st = load_state()
        JOBS[job](b, st, today)
        save_state(st)
    except Exception as e:
        log("error", job=job, error=repr(e), trace=traceback.format_exc()[-1500:])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
