# -*- coding: utf-8 -*-
"""시간 분할 코어-위성 자동매매 (토스증권 Open API) — SCALPING_PORTFOLIO.md / SCALPING_OPERATIONS.md 의 모델

  python src/autotrade/main.py selftest
  python src/autotrade/main.py status
  python src/autotrade/main.py premarket     # 08:35  코어 전일 매수분 시가단일가 매도 + 위성 시가단일가 매수
  python src/autotrade/main.py openfill      # 09:02  코어 매도와 위성 매수가 겹친 날: 매도대금으로 위성 매수
  python src/autotrade/main.py select        # 15:12  휴장 전날이면 코어 후보 선정(동시호가 전 자료)
  python src/autotrade/main.py preclose      # 15:17  휴장 전날에 위성을 들고 있으면 먼저 매도(코어 자금 확보)
  python src/autotrade/main.py close         # 15:21  위성 종가단일가 매도 + 코어 종가단일가 매수
  python src/autotrade/main.py reconcile     # 09:10, 15:45  체결 확인·포지션 갱신
  python src/autotrade/main.py report        # 체결가 vs 공식 시가·종가(체결 충실도)
  --force  시간 창 검사를 건너뛴다(dry 모드에서만 허용)   --date YYYY-MM-DD  기준일(dry 점검용)

모드(.env TRADE_MODE): dry = 주문을 내지 않고 '낼 주문'만 기록 / small = 모든 주문 1주 / live = 전액.
안전장치: STOP 파일, 시간 창, 봇이 산 수량만 매도, 1회 주문 상한, API 상한가 확인, clientOrderId 멱등성.
"""
import os, sys, json, math, datetime as _dt, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "live"))    # pick, krx_calendar (연구 코드)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)                                             # 자동매매 모듈이 가장 먼저 잡히게
import config as C                                                  # noqa: E402
import signals as S                                                 # noqa: E402
from toss import Toss, TossError, KST                               # noqa: E402

STATE = os.path.join(C.STATE_DIR, "state.json")
LEDGER = os.path.join(C.STATE_DIR, "ledger.jsonl")

# 작업별 허용 시간 창 (KST, 시분)
WINDOWS = {"premarket": ((8, 30), (8, 58)), "openfill": ((9, 0), (9, 30)), "select": ((15, 0), (15, 19)),
           "preclose": ((15, 10), (15, 19)), "close": ((15, 20), (15, 28)),
           "reconcile": ((0, 0), (23, 59)), "report": ((0, 0), (23, 59)), "status": ((0, 0), (23, 59))}


# ── 기록 ─────────────────────────────────────────────────────────────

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
    return {"positions": [], "orders": [], "pending": {}}


def save_state(st):
    tmp = STATE + ".tmp"
    json.dump(st, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, STATE)


# ── 중개 어댑터: 실계좌(Toss) / 모의 ──────────────────────────────────

class Broker:
    """dry 모드이거나 키가 없으면 주문을 내지 않는다. 키가 있으면 조회는 실제 API를 쓴다."""

    def __init__(self):
        self.t = None
        if C.has_credentials():
            try:
                self.t = Toss(C.CLIENT_ID, C.CLIENT_SECRET, C.ACCOUNT_SEQ, C.TOKEN_PATH)
                if self.t.account_seq is None:
                    acc = [a for a in self.t.accounts() if a.get("accountType") == "BROKERAGE"]
                    if len(acc) != 1:
                        raise RuntimeError(f"종합매매 계좌가 {len(acc)}개 — .env 에 TOSS_ACCOUNT_SEQ 를 지정할 것")
                    self.t.account_seq = acc[0]["accountSeq"]
            except Exception as e:
                # dry 기록은 토스 접속에 기대지 않는다 — 공인 IP 가 허용 목록 밖이면 403 ip-not-allowed 로
                # 봇이 통째로 멈췄다(2026-10-06). dry 는 오프라인(조회 없이 계획값)으로 계속, 실주문은 멈춘다.
                if C.MODE in ("small", "live"):
                    raise
                log("toss-unavailable", error=repr(e)[:200])
                self.t = None
        self.live_orders = C.MODE in ("small", "live") and self.t is not None
        if C.MODE in ("small", "live") and self.t is None:
            raise RuntimeError(f"TRADE_MODE={C.MODE} 인데 API 키가 없다")

    def capital(self):
        if self.t is None:
            return C.OFFLINE_CAPITAL
        if not self.live_orders:
            # dry: 실제 잔고가 아니라 계획 금액으로 '냈을 주문'을 만든다. 예수금이 0인 계좌로 dry 를 돌리면
            # 주문 기록이 통째로 비어 증명용 dry 기록이 안 쌓인다(2026-10-02 발견). 실제 잔고는 로그에만 남긴다.
            try:
                log("dry-capital", planned=C.OFFLINE_CAPITAL, real_buying_power=self.t.buying_power_krw())
            except Exception:
                pass
            return min(C.OFFLINE_CAPITAL, C.CAPITAL_CAP)
        return min(self.t.buying_power_krw(), C.CAPITAL_CAP)

    def price(self, symbol, fallback=None):
        if self.t is None:
            return fallback
        try:
            return self.t.prices([symbol]).get(symbol, fallback)
        except Exception:
            if self.live_orders:
                raise
            return fallback                                  # dry: 조회 실패는 계획값으로

    def upper_limit(self, symbol):
        if self.t is None:
            return None
        try:
            return self.t.price_limits(symbol)[0]
        except Exception:
            if self.live_orders:
                raise
            return None

    def sellable(self, symbol, want):
        # dry 포지션은 실계좌에 없다 — 실계좌 매도가능 수량(0)을 물으면 dry 매도가 전부 건너뛰어진다(2026-10-06)
        if self.t is None or not self.live_orders:
            return want
        return min(want, self.t.sellable(symbol))

    def place(self, st, *, leg, job, symbol, side, qty, tif, ref_price, today):
        if qty < 1:
            log("skip-zero-qty", leg=leg, symbol=symbol, side=side)
            return None
        est = qty * (ref_price or 0)
        if est > C.MAX_ORDER_KRW:
            log("blocked-max-order", leg=leg, symbol=symbol, side=side, qty=qty, est_krw=est, cap=C.MAX_ORDER_KRW)
            return None
        coid = f"{today.strftime('%Y%m%d')}-{job}-{leg}-{symbol}-{side}"[:36]
        rec = {"date": str(today), "job": job, "leg": leg, "symbol": symbol, "side": side, "qty": int(qty),
               "tif": tif, "ref_price": ref_price, "client_order_id": coid, "status": "PENDING", "order_id": None}
        if LATE:
            rec["late"] = True
        if self.live_orders:
            try:
                r = self.t.place(symbol, side, qty, "MARKET", tif, client_order_id=coid)
                rec["order_id"] = r["orderId"]
            except TossError as e:
                rec["status"], rec["error"] = "REJECTED", str(e)
        else:
            rec["status"], rec["sim_fill_price"] = "SIMULATED", ref_price
        st["orders"].append(rec)
        log("order", **rec)
        return rec


# ── 공통 검사 ─────────────────────────────────────────────────────────

LATE = False                 # 이번 실행이 시간 창을 놓친 dry 지연 실행인가


def guard(job, today, force):
    if os.path.exists(C.KILL_FILE) and job not in ("status", "report", "reconcile"):
        log("halted-by-stop-file", job=job)
        return False
    if not S.cal.is_trading_day(today):
        log("not-trading-day", job=job, date=str(today))
        return False
    if force:
        if C.MODE != "dry":
            raise RuntimeError("--force 는 dry 모드에서만 허용한다")
        return True
    (h1, m1), (h2, m2) = WINDOWS[job]
    t = now()
    if (job == "premarket" and C.MODE == "dry" and t.date() == today and (t.hour, t.minute) > (h2, m2)):
        # PC 가 꺼져 있어 08:35 를 놓쳤다(2026-10-12, 10-19 — 시작 메뉴 전원 끄기, 예약 작업이 못 깨운다).
        # dry 는 같은 날 늦게라도 '그날 시가 매도'를 기록하고 late 표시를 붙인다. 실주문은 시간 창 밖이면 안 낸다.
        global LATE
        LATE = True
        log("late-run", job=job, now=t.isoformat(timespec="seconds"), window=f"{h1:02d}:{m1:02d}-{h2:02d}:{m2:02d}")
        return True
    if t.date() != today or not ((h1, m1) <= (t.hour, t.minute) <= (h2, m2)):
        log("outside-window", job=job, now=t.isoformat(timespec="seconds"), window=f"{h1:02d}:{m1:02d}-{h2:02d}:{m2:02d}")
        return False
    return True


def held(st, leg, open_before=None):
    return [p for p in st["positions"] if p["leg"] == leg and p["status"] == "HELD"
            and (open_before is None or p["entry_date"] < str(open_before))]


# ── 작업 ─────────────────────────────────────────────────────────────

def job_premarket(b, st, today):
    core_exits = held(st, "core", open_before=today)
    for p in core_exits:
        q = b.sellable(p["symbol"], p["qty"])                  # 봇이 산 수량까지만 판다
        r = b.place(st, leg="core", job="premarket", symbol=p["symbol"], side="SELL", qty=q, tif="OPG",
                    ref_price=p.get("entry_price"), today=today)
        if r and r["status"] != "REJECTED":
            p["status"] = "CLOSING"                            # 재실행해도 두 번 팔지 않게
    sat = S.satellite(today, C.SAT_THRESHOLD, C.SAT_REGIME_FILTER)
    log("satellite-signal", date=str(today), **sat)
    if not sat["trade"]:
        return
    if sat_bought_today(st, today) or st["pending"].get("sat_buy") == str(today):
        log("satellite-already-handled", date=str(today))          # 재실행해도 두 번 사지 않는다
        return
    if core_exits:                                         # 시가 매도대금은 체결 전이라 지금은 못 쓴다 → 09:02
        st["pending"]["sat_buy"] = str(today)
        log("satellite-deferred-to-openfill", reason="core exits at the same opening auction")
        return
    buy_satellite(b, st, today, job="premarket", tif="OPG", buffer=1.05)


def sat_bought_today(st, today):
    return any(o["leg"] == "sat" and o["side"] == "BUY" and o["date"] == str(today) and o["status"] != "REJECTED"
               for o in st["orders"])


def buy_satellite(b, st, today, job, tif, buffer):
    if sat_bought_today(st, today):
        log("satellite-already-bought", date=str(today), job=job)
        return
    ref = b.price(C.SAT_SYMBOL, fallback=S.yahoo_daily(f"{C.SAT_SYMBOL}.KS", 10)["close"].iloc[-1])
    cap = b.capital()
    qty = int(cap // (ref * buffer * (1 + C.FEE)))            # 시가 갭을 감안해 여유를 둔다
    if C.MODE == "small":
        qty = min(qty, 1)
    r = b.place(st, leg="sat", job=job, symbol=C.SAT_SYMBOL, side="BUY", qty=qty, tif=tif, ref_price=ref, today=today)
    if r and r["status"] in ("PENDING", "SIMULATED"):
        st["positions"].append({"leg": "sat", "symbol": C.SAT_SYMBOL, "qty": r["qty"], "entry_date": str(today),
                                "entry_price": ref, "status": "HELD" if r["status"] == "SIMULATED" else "OPENING",
                                "client_order_id": r["client_order_id"]})


def job_openfill(b, st, today):
    if st["pending"].get("sat_buy") != str(today):
        log("nothing-to-do", job="openfill")
        return
    buy_satellite(b, st, today, job="openfill", tif="DAY", buffer=1.003)
    st["pending"].pop("sat_buy", None)


def job_select(b, st, today):
    cs = S.core_signal(today)
    log("core-signal", date=str(today), **cs)
    if not cs["is_signal"]:
        return
    import pick                                            # src/live/pick.py — 연구와 같은 선정 규칙
    cap = b.capital()
    pool, _, meta = pick.select(topn=20, slots=C.CORE_SLOTS, cash=cap, today=today)
    cands = pool[["code", "name", "price", "rvol", "rank"]].to_dict("records")
    st["pending"]["core_candidates"] = {"date": str(today), "capital": cap, "items": cands,
                                        "source": pick.classify(meta.get("asof"), meta["today"], meta.get("run_at"))}
    # 후보 전체(순위·rvol)와 기준 시각을 남긴다 — 수동 선정과 어긋날 때 사후에 원인을 가릴 수 있게
    log("core-candidates", n=len(cands), capital=cap, top=[c["code"] for c in cands[:C.CORE_SLOTS]],
        source=st["pending"]["core_candidates"]["source"], asof=meta.get("asof"), run_at=meta.get("run_at"),
        pool_n=meta.get("pool_n"),
        items=[[c["code"], int(c["rank"]), round(float(c["rvol"]), 3)] for c in cands])


def job_preclose(b, st, today):
    if not S.core_signal(today)["is_signal"]:
        return
    for p in held(st, "sat"):
        r = b.place(st, leg="sat", job="preclose", symbol=p["symbol"], side="SELL", qty=b.sellable(p["symbol"], p["qty"]),
                    tif="DAY", ref_price=b.price(p["symbol"], p.get("entry_price")), today=today)
        if r and r["status"] != "REJECTED":
            p["status"] = "CLOSING"


def job_close(b, st, today):
    for p in held(st, "sat"):                              # 15:20~15:30 DAY 시장가 = 종가 단일가 참여
        r = b.place(st, leg="sat", job="close", symbol=p["symbol"], side="SELL", qty=b.sellable(p["symbol"], p["qty"]),
                    tif="DAY", ref_price=b.price(p["symbol"], p.get("entry_price")), today=today)
        if r and r["status"] != "REJECTED":
            p["status"] = "CLOSING"
    cc = st["pending"].get("core_candidates")
    if not cc or cc["date"] != str(today):
        return
    cap = b.capital()
    per = cap / C.CORE_SLOTS
    placed = 0
    for c in cc["items"]:
        if placed >= C.CORE_SLOTS:
            break
        px = b.price(c["code"], c["price"])
        up = b.upper_limit(c["code"])
        if up is not None and px >= up * 0.999:
            log("skip-limit-up", symbol=c["code"], price=px, upper=up)
            continue
        qty = int(per // (px * 1.003 * (1 + C.FEE)))
        if C.MODE == "small":
            qty = min(qty, 1)
        if qty < 1:
            continue
        r = b.place(st, leg="core", job="close", symbol=c["code"], side="BUY", qty=qty, tif="DAY", ref_price=px, today=today)
        if r and r["status"] in ("PENDING", "SIMULATED"):
            st["positions"].append({"leg": "core", "symbol": c["code"], "qty": r["qty"], "entry_date": str(today),
                                    "entry_price": px, "status": "HELD" if r["status"] == "SIMULATED" else "OPENING",
                                    "client_order_id": r["client_order_id"]})
            placed += 1
    st["pending"].pop("core_candidates", None)


def job_reconcile(b, st, today):
    """체결 결과로 포지션을 갱신한다. dry(SIMULATED)는 즉시 반영돼 있으므로 매도만 닫는다."""
    for o in st["orders"]:
        if o["status"] in ("PENDING", "PARTIAL_FILLED") and o.get("order_id") and b.t is not None:
            r = b.t.order(o["order_id"])
            o["status"] = r["status"]
            ex = r.get("execution") or {}
            o["filled_qty"] = int(float(ex.get("filledQuantity") or 0))
            o["avg_price"] = float(ex["averageFilledPrice"]) if ex.get("averageFilledPrice") else None
            o["filled_at"] = ex.get("filledAt")
            log("order-update", client_order_id=o["client_order_id"], status=o["status"],
                filled_qty=o["filled_qty"], avg_price=o["avg_price"])
    by_coid = {o["client_order_id"]: o for o in st["orders"]}
    for p in st["positions"]:
        if p["status"] == "OPENING":
            o = by_coid.get(p["client_order_id"])
            if o and o["status"] in ("FILLED", "PARTIAL_FILLED", "CANCELED") and o.get("filled_qty"):
                p["qty"], p["entry_price"], p["status"] = o["filled_qty"], o["avg_price"], "HELD"
            elif o and o["status"] in ("REJECTED", "CANCELED") and not o.get("filled_qty"):
                p["status"] = "NOT_FILLED"
        if p["status"] in ("CLOSING", "HELD"):
            sells = [o for o in st["orders"] if o["symbol"] == p["symbol"] and o["side"] == "SELL"
                     and o["date"] >= p["entry_date"] and o["leg"] == p["leg"]]
            if sells and all(o["status"] in ("FILLED", "SIMULATED") for o in sells):
                p["status"], p["exit_date"] = "CLOSED", sells[-1]["date"]
                p["exit_price"] = sells[-1].get("avg_price") or sells[-1].get("sim_fill_price")
    log("reconciled", held=[(p["leg"], p["symbol"], p["qty"]) for p in st["positions"] if p["status"] == "HELD"])


def job_report(b, st, today):
    """실계좌 체결가를 공식 단일가(Yahoo 일봉 시가·종가 = KRX 단일가)와 비교한다 — 체결 충실도."""
    rows = []
    for o in st["orders"]:
        if not o.get("avg_price"):
            continue
        try:
            d = S.yahoo_daily(f"{o['symbol']}.{market_suffix(o['symbol'])}", 30)
        except Exception:
            continue
        day = d[d.index == o["date"]]
        if len(day) == 0:
            continue
        official = day["open"].iloc[0] if o["tif"] == "OPG" or o["job"] == "openfill" else day["close"].iloc[0]
        slip = (o["avg_price"] / official - 1) * (1 if o["side"] == "BUY" else -1)
        rows.append({"date": o["date"], "job": o["job"], "symbol": o["symbol"], "side": o["side"],
                     "fill": o["avg_price"], "official": official, "slippage_%": round(slip * 100, 4)})
    for r in rows:
        print(r)
    log("report", n=len(rows), mean_slippage_pct=(sum(r["slippage_%"] for r in rows) / len(rows)) if rows else None)


def market_suffix(code):
    import pandas as pd
    u = pd.read_csv(os.path.join(C.ROOT, "data", "interim", "universe.csv"), dtype={"itemCode": str})
    m = dict(zip(u["itemCode"], u["market"])).get(code)
    return "KQ" if m == "KOSDAQ" else "KS"


def job_status(b, st, today):
    log("status", mode=C.MODE, credentials=C.has_credentials(), stop_file=os.path.exists(C.KILL_FILE),
        trading_day=S.cal.is_trading_day(today), core=S.core_signal(today),
        positions=[p for p in st["positions"] if p["status"] in ("HELD", "OPENING", "CLOSING")],
        pending=st["pending"], capital=b.capital())


JOBS = {"premarket": job_premarket, "openfill": job_openfill, "select": job_select, "preclose": job_preclose,
        "close": job_close, "reconcile": job_reconcile, "report": job_report, "status": job_status}


def main(argv):
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in argv if not a.startswith("--")]
    job = args[0] if args else "status"
    if job == "selftest":                                       # src/live/selftest.py 와 이름이 같아 경로로 부른다
        import importlib.util
        sp = importlib.util.spec_from_file_location("autotrade_selftest", os.path.join(HERE, "selftest.py"))
        m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
        return m.run()
    force = "--force" in argv
    today = now().date()
    if "--date" in argv:
        today = _dt.date.fromisoformat(argv[argv.index("--date") + 1])
        if C.MODE != "dry":
            raise RuntimeError("--date 는 dry 모드에서만 허용한다")
        force = True
    try:
        if job not in ("status", "report", "reconcile") and not guard(job, today, force):
            return 0
        b = Broker()
        st = load_state()
        JOBS[job](b, st, today)
        save_state(st)
    except Exception as e:                                   # 스케줄러가 오류 창을 띄우지 않게 기록만 한다
        log("error", job=job, error=repr(e), trace=traceback.format_exc()[-1500:])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
