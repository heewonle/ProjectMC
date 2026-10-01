# -*- coding: utf-8 -*-
"""trade.py 자체 검사 — 가짜 중개·임시 상태 파일로 주문 로직만 시험한다(네트워크·실계좌 없음).

    python src/fundamental/selftest_trade.py
"""
import os, sys, json, tempfile, datetime as _dt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trade as T          # noqa: E402

R = []


def check(name, cond):
    R.append((name, bool(cond)))
    print(("  ok   " if cond else "  FAIL ") + name)


class FakeToss:
    def __init__(self, bp=1_000_000, sellable=None):
        self.bp, self._sell, self.placed = bp, sellable or {}, []

    def prices(self, codes):
        return {c: 10_000.0 for c in codes}

    def buying_power_krw(self):
        return self.bp

    def sellable(self, code):
        return self._sell.get(code, 0)

    def place(self, code, side, qty, typ, tif, client_order_id=None):
        self.placed.append((code, side, qty, typ, tif, client_order_id))
        return {"orderId": f"o{len(self.placed)}"}

    def order(self, oid):
        i = int(oid[1:]) - 1
        return {"status": "FILLED", "filledQuantity": str(self.placed[i][2]), "averageFilledPrice": "10000"}


def fake_broker(mode="live", **kw):
    b = T.Broker.__new__(T.Broker)
    b.t, b.live = FakeToss(**kw), True
    T.C.MODE = mode
    return b


def main():
    tmp = tempfile.mkdtemp()
    T.STATE, T.LEDGER = os.path.join(tmp, "s.json"), os.path.join(tmp, "l.jsonl")
    T.C.KILL_FILE = os.path.join(tmp, "STOP")
    today = _dt.date(2026, 11, 30)
    px = {c: 10_000.0 for c in "ABCDE"}

    print("[plan_orders]")
    s, b, m = T.plan_orders(["A", "B"], {}, px, 1_000_000, 1.0, 1_000_000)
    check("빈 계좌 → 종목당 50주씩 매수", sorted(b) == [("A", 50), ("B", 50)] and not s)
    s, b, m = T.plan_orders(["A", "B"], {"A": 50, "C": 7}, px, 1_000_000, 1.0, 1_000_000)
    check("명단에서 빠진 C 는 전량 매도", ("C", 7) in s)
    check("이미 목표 수량인 A 는 거래 없음", all(c != "A" for c, _ in s + b))
    s, b, m = T.plan_orders(["A"], {"A": 95}, px, 1_000_000, 1.0, 0)
    check("띠(25%) 안의 차이(5주)는 거래 안 함", not s and not b)
    s, b, m = T.plan_orders(["A", "B"], {"A": 100}, px, 1_000_000, 0.5, 1_000_000)
    check("국면 50% → A 를 25주로 줄인다", ("A", 75) in s and ("B", 25) in b)
    s, b, m = T.plan_orders(["A", "B"], {}, px, 1_000_000, 1.0, 300_000)
    check("매수가능금액 부족 → 비례 축소", sum(q for _, q in b) * 10_000 <= 300_000 and m["scaled"] < 1)

    print("[주문]")
    br = fake_broker("live")
    st = T.load_state()
    T.C.MAX_ORDER_KRW = 10_000_000
    br.place(st, "A", "BUY", 10, 10_000.0, today)
    br.place(st, "A", "BUY", 10, 10_000.0, today)
    check("같은 날 같은 주문은 한 번만 (재실행 안전)", len(br.t.placed) == 1)
    check("시장가 DAY 주문(종가 동시호가)", br.t.placed[0][3:5] == ("MARKET", "DAY"))
    br2 = fake_broker("small")
    st2 = T.load_state()
    br2.place(st2, "B", "BUY", 30, 10_000.0, today)
    check("small 모드는 1주", br2.t.placed[0][2] == 1)
    T.C.MAX_ORDER_KRW = 50_000
    br3 = fake_broker("live")
    st3 = T.load_state()
    br3.place(st3, "C", "BUY", 10, 10_000.0, today)
    check("1회 주문 상한 초과 차단", not br3.t.placed)
    T.C.MAX_ORDER_KRW = 10_000_000

    print("[체결 반영]")
    T.job_reconcile(br, st, today)
    check("체결 → 보유 10주", st["positions"].get("A") == 10)
    T.job_reconcile(br, st, today)
    check("두 번 반영하지 않음", st["positions"].get("A") == 10)

    print("[재조정 전체 흐름]")
    import pandas as pd
    T.targets = lambda n=T.N, naver_mcap=True: (pd.DataFrame({"code": ["A", "B"], "name": ["가", "나"]}),
                                                pd.Timestamp(today))
    T.kospi_regime = lambda: (True, 2500.0, 2400.0)
    T.CAP = 1_000_000
    T.INDEX_W = 0.0
    br4 = fake_broker("live", bp=1_000_000, sellable={"X": 3})
    st4 = {"positions": {"X": 5}, "list": ["X"], "list_ym": "2026-10", "orders": []}
    T.job_rebalance(br4, st4, today)
    sides = {(c, sd): q for c, sd, q, *_ in br4.t.placed}
    check("11월(교체 월) → 새 명단 A,B", st4["list"] == ["A", "B"])
    check("봇 보유 X 매도는 판매가능수량(3) 이내", sides.get(("X", "SELL")) == 3)
    st5 = {"positions": {"A": 50}, "list": ["A"], "list_ym": "2026-11", "orders": []}
    br5 = fake_broker("live")
    T.job_rebalance(br5, st5, _dt.date(2026, 12, 30))
    check("12월(교체 아님) → 명단 유지", st5["list"] == ["A"])

    print("[지수 혼합]")
    check("지수 0주 → 60% 만큼 매수", T.plan_index(0, 10_000.0, 1_000_000, 0.6) == ("BUY", 60))
    check("비중 55%(띠 안) → 거래 없음", T.plan_index(55, 10_000.0, 1_000_000, 0.6) is None)
    check("비중 75%(띠 밖) → 60% 로 매도", T.plan_index(75, 10_000.0, 1_000_000, 0.6) == ("SELL", 15))
    T.INDEX_W, T.INDEX_SYM = 0.6, "IDX"
    br6 = fake_broker("live", bp=1_000_000)
    st6 = {"positions": {}, "list": ["A", "B"], "list_ym": "2026-12", "orders": []}
    T.job_rebalance(br6, st6, _dt.date(2027, 1, 29))
    q6 = {c: q for c, sd, q, *_ in br6.t.placed if sd == "BUY"}
    check("빈 계좌: 지수 60주 + 종목 각 20주", q6 == {"IDX": 60, "A": 20, "B": 20})
    T.INDEX_W = 0.0

    print("[가드]")
    open(T.C.KILL_FILE, "w").close()
    check("STOP 파일이면 재조정 정지", T.guard("rebalance", today, False) is False)
    os.remove(T.C.KILL_FILE)
    check("월말이 아니면 정지", T.guard("rebalance", _dt.date(2026, 11, 16), False) is False)
    T.C.MODE = "live"
    try:
        T.guard("rebalance", today, True)
        check("--force 는 dry 에서만", False)
    except RuntimeError:
        check("--force 는 dry 에서만", True)
    T.C.MODE = "dry"

    bad = [n for n, ok in R if not ok]
    print(f"\n{len(R) - len(bad)}/{len(R)} 통과")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
