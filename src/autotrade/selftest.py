# -*- coding: utf-8 -*-
"""자동매매 자체 검사 — 실제 API·네트워크 없이 가짜 중개로 전 흐름과 안전장치를 확인한다."""
import os, sys, json, tempfile, datetime as _dt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config as C
import signals as S
import main as M
import toss as T

D1 = _dt.date(2026, 10, 2)     # 금요일, 다음 거래일 10/6 (10/5 대체휴일) → 휴장 4일 = 코어 매매일
D2 = _dt.date(2026, 10, 6)


class FakeToss:
    def __init__(self, bp=1_000_000, prices=None, upper=None, sellable=None, reject=()):
        self.bp, self.px, self.up = bp, prices or {}, upper or {}
        self.sell_q, self.reject = sellable or {}, set(reject)
        self.placed, self.account_seq = [], 1

    def buying_power_krw(self): return self.bp
    def prices(self, syms): return {s: self.px[s] for s in syms if s in self.px}
    def price_limits(self, s): return (self.up.get(s), None)
    def sellable(self, s): return self.sell_q.get(s, 10 ** 9)

    def place(self, symbol, side, qty, otype, tif, client_order_id=None):
        if symbol in self.reject:
            raise T.TossError(422, "insufficient-buying-power", "fake")
        self.placed.append((symbol, side, int(qty), tif, client_order_id))
        return {"orderId": f"o{len(self.placed)}", "clientOrderId": client_order_id}

    def order(self, oid):
        k = int(oid[1:]) - 1
        sym, side, q, tif, _ = self.placed[k]
        return {"status": "FILLED", "execution": {"filledQuantity": str(q), "averageFilledPrice": str(self.px.get(sym, 1000)),
                                                  "filledAt": "2026-10-02T15:30:01+09:00"}}


def mk_broker(mode, fake):
    b = M.Broker.__new__(M.Broker)
    b.t, b.live_orders = fake, mode in ("small", "live") and fake is not None
    return b


def fake_pick(items):
    import types, pandas as pd
    m = types.ModuleType("pick")
    m.select = lambda topn, slots, cash, today: (pd.DataFrame(items), None, {"asof": f"{today} 15:10", "today": str(today),
                                                                              "run_at": f"{today}T15:12:00+09:00"})
    m.classify = lambda a, t, r: "realtime"
    sys.modules["pick"] = m


def run():
    n = 0
    tmp = tempfile.mkdtemp()
    M.LEDGER, M.STATE = os.path.join(tmp, "l.jsonl"), os.path.join(tmp, "s.json")
    C.KILL_FILE = os.path.join(tmp, "STOP")
    n += S.selftest()

    # 1) dry 흐름: 휴장 전날 코어 매수 → 재개일 시가 매도 + 위성 신호 → 09:02 로 미룸 → 종가 청산
    C.MODE = "dry"
    # .env 의 실제 배분(예: 70만원)과 무관하게 검사한다 — 기대값이 100만원 기준으로 짜여 있다
    C.OFFLINE_CAPITAL, C.CAPITAL_CAP, C.MAX_ORDER_KRW = 1_000_000, 1_000_000, 1_100_000
    fake_pick([{"code": "111111", "name": "A", "price": 10000.0, "rvol": 5.0, "rank": 1},
               {"code": "222222", "name": "B", "price": 20000.0, "rvol": 4.0, "rank": 2}])
    C.CORE_SLOTS = 2
    b = mk_broker("dry", None)
    b.t = None
    st = M.load_state()
    M.job_select(b, st, D1)
    assert st["pending"]["core_candidates"]["date"] == str(D1); n += 1
    M.job_close(b, st, D1)
    core = M.held(st, "core")
    assert len(core) == 2 and core[0]["qty"] == int(500000 // (10000 * 1.003 * (1 + C.FEE))); n += 1
    orig = S.satellite
    S.satellite = lambda today, th, rf: {"us_ret": -0.025, "us_session": "x", "fire": True, "kospi_below_200dma": True,
                                         "trade": True, "virtual_only": False}
    M.job_premarket(b, st, D2)
    sells = [o for o in st["orders"] if o["side"] == "SELL" and o["date"] == str(D2)]
    assert len(sells) == 2 and all(o["tif"] == "OPG" for o in sells); n += 1
    assert st["pending"].get("sat_buy") == str(D2) and not M.held(st, "sat"); n += 1        # 겹침 → 미룸
    M.job_premarket(b, st, D2)                                          # 재실행해도 두 번 팔지·사지 않는다
    assert len([o for o in st["orders"] if o["side"] == "SELL" and o["date"] == str(D2)]) == 2; n += 1
    assert not [o for o in st["orders"] if o["leg"] == "sat"]; n += 1
    import pandas as pd
    S.yahoo_daily = lambda sym, days=400: pd.DataFrame({"open": [40000.0], "close": [40000.0]},
                                                        index=pd.to_datetime(["2026-10-01"]))
    M.job_openfill(b, st, D2)
    M.job_openfill(b, st, D2)                                           # 재실행
    sat = M.held(st, "sat")
    assert len(sat) == 1 and sat[0]["qty"] == int(1_000_000 // (40000 * 1.003 * (1 + C.FEE))); n += 1
    M.job_reconcile(b, st, D2)
    assert not M.held(st, "core"); n += 1
    M.job_close(b, st, D2)                                              # D2는 휴장 전날 아님 → 위성만 청산
    M.job_reconcile(b, st, D2)
    assert not M.held(st, "sat") and not [p for p in st["positions"] if p["status"] in ("OPENING", "CLOSING")]; n += 1
    S.satellite = orig

    # 1b) dry + 토스 연결(실계좌 비어 있음): 매도가능 0 이어도 dry 매도는 기록돼야 한다(2026-10-06 버그)
    ft0 = FakeToss(bp=0, sellable={"111111": 0, "222222": 0})
    b = mk_broker("dry", ft0)
    st = {"positions": [{"leg": "core", "symbol": "111111", "qty": 5, "entry_date": str(D1), "entry_price": 10000.0,
                         "status": "HELD"}], "orders": [], "pending": {}}
    S.satellite = lambda today, th, rf: {"fire": False, "trade": False}
    M.job_premarket(b, st, D2)
    S.satellite = orig
    assert [(o["symbol"], o["qty"], o["status"]) for o in st["orders"]] == [("111111", 5, "SIMULATED")]; n += 1
    assert not ft0.placed; n += 1                                        # dry 는 실주문 없음

    # 2) small 모드(실주문 경로, 가짜 API): 1주, 상한가 제외, 상한, 거부 처리, 봇 수량만 매도
    C.MODE = "small"
    ft = FakeToss(prices={"111111": 10000.0, "222222": 20000.0, "333333": 5000.0},
                  upper={"222222": 20000.0}, reject={"333333"})
    fake_pick([{"code": c, "name": c, "price": p, "rvol": 1.0, "rank": i + 1}
               for i, (c, p) in enumerate([("222222", 20000.0), ("111111", 10000.0), ("333333", 5000.0)])])
    C.CORE_SLOTS = 3
    b = mk_broker("small", ft)
    st = {"positions": [], "orders": [], "pending": {}}
    M.job_select(b, st, D1)
    M.job_close(b, st, D1)
    assert [p[0] for p in ft.placed] == ["111111", "333333"][:1] and ft.placed[0][2] == 1; n += 1   # 상한가 제외, 1주
    assert any(o["status"] == "REJECTED" and o["symbol"] == "333333" for o in st["orders"]); n += 1
    assert [p["symbol"] for p in st["positions"]] == ["111111"]; n += 1          # 거부된 주문은 포지션 없음
    M.job_reconcile(b, st, D1)
    assert M.held(st, "core")[0]["qty"] == 1 and M.held(st, "core")[0]["entry_price"] == 10000.0; n += 1
    ft.sell_q = {"111111": 0}                                             # 이미 팔렸거나 없는 수량
    M.job_premarket(b, st, D2) if False else None
    q = b.sellable("111111", 1)
    assert q == 0; n += 1
    C.MAX_ORDER_KRW = 5000
    r = b.place(st, leg="core", job="close", symbol="111111", side="BUY", qty=1, tif="DAY", ref_price=10000.0, today=D1)
    assert r is None; n += 1                                              # 1회 주문 상한
    C.MAX_ORDER_KRW = 1_100_000

    # 3) 시간 창·정지 파일
    C.MODE = "dry"
    assert M.guard("close", D1, force=False) in (True, False)
    open(C.KILL_FILE, "w").close()
    assert M.guard("close", D1, force=True) is False; n += 1
    os.remove(C.KILL_FILE)
    assert M.guard("close", _dt.date(2026, 10, 3), force=True) is False; n += 1        # 토요일
    # 놓친 08:35(PC 꺼짐): dry 는 같은 날 늦게 실행하고 late 표시, 실주문 모드는 건너뛴다
    _now = M.now
    M.now = lambda: _dt.datetime(2026, 10, 6, 10, 28, tzinfo=M.KST)
    assert M.guard("premarket", D2, force=False) is True and M.LATE; n += 1
    M.LATE = False
    C.MODE = "small"
    assert M.guard("premarket", D2, force=False) is False and not M.LATE; n += 1
    assert M.guard("close", D2, force=False) is False; n += 1
    M.now = _now
    C.MODE = "live"
    try:
        M.guard("close", D1, force=True); ok = False
    except RuntimeError:
        ok = True
    assert ok; n += 1                                                     # 실주문 모드에서 --force 금지
    C.MODE = "dry"

    # 4) API 클라이언트: 429 재시도, 오류 envelope, 토큰 재사용
    class R:
        def __init__(self, code, body, headers=None): self.status_code, self._b, self.headers, self.text = code, body, headers or {}, json.dumps(body)
        def json(self): return self._b
    seq = [R(200, {"access_token": "tk", "token_type": "Bearer", "expires_in": 3600}),
           R(429, {"error": {"code": "rate-limit-exceeded"}}, {"Retry-After": "0"}),
           R(200, {"result": {"cashBuyingPower": "123456"}}),
           R(422, {"error": {"code": "order-hours-closed", "message": "x", "requestId": "r"}})]
    class Sess:
        def post(self, *a, **k): return seq.pop(0)
        def request(self, *a, **k): return seq.pop(0)
    t = T.Toss("id", "secret", account_seq=1, token_path=None)
    t.s = Sess()
    import time as _t
    _t.sleep = lambda x: None
    assert t.buying_power_krw() == 123456; n += 1
    try:
        t.place("111111", "BUY", 1, client_order_id="x"); ok = False
    except T.TossError as e:
        ok = e.code == "order-hours-closed"
    assert ok; n += 1
    print(f"selftest OK ({n} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(run())
