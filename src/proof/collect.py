# -*- coding: utf-8 -*-
"""흩어진 기록을 증명 장부로 모은다 — 각 시스템은 그대로 두고 읽기만 한다.

  트랙 A  수동 전진검증  results/live/  prereg_* · select_* · settle_* · fills_*
          토스 코어-위성  results/autotrade/ledger.jsonl
  트랙 B  토스 재무+지수  results/autotrade/fund_ledger.jsonl
  트랙 C  대조군         results/live/track_intraday3.csv (장중 복합신호, 무주문)
  기준선                results/live/track_index.csv (KOSPI)

하루 한 번 src/live/auto.py track(평일 18시) 끝에서 돈다. 몇 번 돌려도 같은 내용은 다시 안 붙는다.
정산이 다시 계산돼 내용이 바뀌면 '정정' 레코드가 붙는다(ledger.append 의 revises).
2026-10-02 KRX 종가 정정 이전의 원래 정산(settle_*_naver_nxt)은 처음 한 번만 원본으로 넣고, 그 위에
정정본이 붙는다 — 그래서 장부만 봐도 무엇이 언제 왜 바뀌었는지 보인다.

    python src/proof/collect.py [--verify]
"""
import os, sys, json, glob

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import ledger as L          # noqa: E402
import pandas as pd         # noqa: E402

LIVE = os.environ.get("PROJECTMC_LIVE_DIR") or os.path.join(ROOT, "results", "live")
AUTO = os.path.join(ROOT, "results", "autotrade")
SKIP_EVENTS = {"status", "outside-window", "not-month-end", "not-trading-day", "halted-by-stop-file"}
PRIVATE = {"buying_power", "capital", "held_value", "cap", "cash", "account", "account_seq", "accountSeq",
           "need", "positions", "trace", "real_buying_power", "planned"}


def _csv_rows(p, cols=None):
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p, dtype={"code": str})
    if "code" in d:
        d["code"] = d["code"].str.zfill(6)
    if cols:
        d = d[[c for c in cols if c in d]]
    return json.loads(d.to_json(orient="records", force_ascii=False))


def _json(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def track_a_live(existing):
    items = []
    for p in sorted(glob.glob(os.path.join(LIVE, "prereg_*.json"))):
        tag = os.path.basename(p)[7:-5]
        j = _json(p)
        items.append(dict(track="A", system="live", kind="prereg", key=f"A:live:prereg:{tag}",
                          mode="prereg", source="prereg",
                          payload=dict(meta=j, ratio=_csv_rows(p[:-5] + "_ratio.csv"),
                                       cash=_csv_rows(p[:-5] + "_cash.csv"))))
    for p in sorted(glob.glob(os.path.join(LIVE, "select_*.json"))):
        tag = os.path.basename(p)[7:-5]
        j = _json(p)
        rows = _csv_rows(p[:-5] + ".csv", ["rank", "code", "name", "price", "rvol", "limit_up", "qty", "order_krw"])
        items.append(dict(track="A", system="live", kind="select", key=f"A:live:select:{tag}",
                          mode=j.get("mode"), source=j.get("source"), payload=dict(meta=j, rows=rows)))
    for p in sorted(glob.glob(os.path.join(LIVE, "settle_*.json"))):
        name = os.path.basename(p)[7:-5]
        if name.endswith("_naver_nxt"):
            continue
        tag = name
        key = f"A:live:settle:{tag}"
        cols = ["rank", "code", "qty", "buy_close", "close_src", "sell_open", "model_net",
                "buy_fill", "sell_fill", "real_net", "track_err"]
        orig = os.path.join(LIVE, f"settle_{tag}_naver_nxt.json")
        if key not in existing and os.path.exists(orig):
            jo = _json(orig)
            items.append(dict(track="A", system="live", kind="settle", key=key,
                              mode=jo.get("mode"), source=jo.get("source"),
                              payload=dict(meta=jo, rows=_csv_rows(orig[:-5] + ".csv", cols),
                                           note="원래 정산 — 매수일 종가가 네이버(NXT 애프터마켓 최종가)")))
        j = _json(p)
        items.append(dict(track="A", system="live", kind="settle", key=key,
                          mode=j.get("mode"), source=j.get("source"),
                          payload=dict(meta=j, rows=_csv_rows(p[:-5] + ".csv", cols))))
    for p in sorted(glob.glob(os.path.join(LIVE, "fills_*.csv"))):
        tag = os.path.basename(p)[6:-4]
        items.append(dict(track="A", system="live", kind="fill", key=f"A:live:fill:{tag}",
                          mode="live", source="realtime", payload=dict(rows=_csv_rows(p))))
    return items


def toss(path, track, system):
    items = []
    if not os.path.exists(path):
        return items
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        ev = e.get("event", "?")
        if ev in SKIP_EVENTS:
            continue
        sym = e.get("symbol") or e.get("code") or ""
        # 장부는 GitHub 에 커밋된다 — 계좌 잔고·운용 자금 같은 개인 금융정보는 넣지 않는다.
        # 증명에 필요한 것(종목·수량·주문/체결가·모드)만 남긴다.
        e = {k: v for k, v in e.items() if k not in PRIVATE}
        items.append(dict(track=track, system=system, kind=ev,
                          key=f"{track}:{system}:{ev}:{e.get('ts')}:{sym}:{e.get('client_order_id', '')}",
                          mode=e.get("mode"), source="realtime", payload=e))
    return items


def csv_track(p, track, system, name):
    items = []
    if not os.path.exists(p):
        return items
    d = pd.read_csv(p)
    for r in json.loads(d.to_json(orient="records", force_ascii=False)):
        items.append(dict(track=track, system=system, kind="track", key=f"{track}:{system}:{name}:{r.get('date')}",
                          mode=r.get("mode"), source=r.get("source"), payload=r))
    return items


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    existing = {r["key"] for r in L.read()}
    items = []
    items += track_a_live(existing)
    items += toss(os.path.join(AUTO, "ledger.jsonl"), "A", "toss_core")
    items += toss(os.path.join(AUTO, "fund_ledger.jsonl"), "B", "toss_fund")
    items += csv_track(os.path.join(LIVE, "track_intraday3.csv"), "C", "live", "intraday3")
    items += csv_track(os.path.join(LIVE, "track_index.csv"), "C", "live", "kospi_index")
    n = L.append(items)
    ok, bad, total = L.verify()
    recs = L.read()
    rev = sum(1 for r in recs if r.get("revises"))
    print(f"증명 장부: 이번에 {n}건 추가 / 전체 {total}건 (정정 {rev}건) / 해시 사슬 {'정상' if ok else f'깨짐 seq {bad}'}")
    by = pd.DataFrame([dict(track=r["track"], system=r["system"], kind=r["kind"], mode=r["mode"]) for r in recs])
    if len(by):
        print(by.value_counts().rename("건").to_string())
    return 0 if ok else 1


if __name__ == "__main__":
    if "--verify" in sys.argv:
        sys.stdout.reconfigure(encoding="utf-8")
        print(L.verify())
        sys.exit(0)
    sys.exit(main())
