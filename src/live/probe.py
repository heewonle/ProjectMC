# -*- coding: utf-8 -*-
"""장중 시세 탐침 — 선정에 쓰는 데이터가 실제로 실시간인지 확인한다.

pick.py 는 네이버 시가총액 API 의 accumulatedTradingValue 를 '당일 거래대금'
으로 쓴다. 이게 장중에 실제로 누적·갱신된다는 것이 전제인데, 장 마감 후에만
확인해봤다. 전제가 틀리면 매매일 유일한 표본이 조용히 못 쓰게 된다.

  python src/live/probe.py            # 지금 찍는다
  python src/live/probe.py --compare  # 이전 탐침과 비교

두 번 찍어서 시장 전체 거래대금이 늘었으면 누적이 맞다.
"""
import os, sys, json, glob, datetime as _dt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from common import RESULTS
import pick
import source

PROBE = os.path.join(source.LIVE, "probe")
os.makedirs(PROBE, exist_ok=True)


def take():
    snap = pd.concat([pick.snapshot("KOSPI"), pick.snapshot("KOSDAQ")], ignore_index=True)
    run_at = _dt.datetime.now(pick.KST).replace(microsecond=0)
    asof = snap["asof"].iloc[0]
    live = snap[snap["val"] > 0]
    return dict(
        run_at=run_at.isoformat(),
        asof=asof,
        status=snap["status"].iloc[0],
        lag_min=pick.lag_minutes(asof, run_at),
        source=pick.classify(asof, run_at.date().isoformat(), run_at.isoformat()),
        n_stocks=int(len(snap)),
        n_traded=int(len(live)),
        total_val=float(live["val"].sum()),
        top_code=str(live.sort_values("val", ascending=False)["code"].iloc[0]),
        top_val=float(live["val"].max()),
    )


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = take()
    print("=" * 78)
    print(f"■ 장중 시세 탐침  {p['run_at'][:19]} (KST)")
    print("=" * 78)
    print(f"  시장 상태   : {p['status']}")
    print(f"  자료 시각   : {p['asof']}")
    print(f"  지연        : {p['lag_min']:,.1f}분" if p["lag_min"] is not None
          else "  지연        : 계산 불가")
    print(f"  출처 판정   : {p['source']}")
    print(f"  종목 수     : {p['n_stocks']:,} (거래 발생 {p['n_traded']:,})")
    print(f"  시장 거래대금: {p['total_val']/1e12:,.2f}조원")
    print(f"  최대 종목   : {p['top_code']} {p['top_val']/1e8:,.0f}억")

    prev = sorted(glob.glob(os.path.join(PROBE, "probe_*.json")))
    if prev:
        q = json.load(open(prev[-1], encoding="utf-8"))
        dt_min = (_dt.datetime.fromisoformat(p["run_at"])
                  - _dt.datetime.fromisoformat(q["run_at"])).total_seconds() / 60
        dv = p["total_val"] - q["total_val"]
        print()
        print(f"  [직전 탐침 {q['run_at'][11:19]} 대비 {dt_min:,.0f}분 경과]")
        print(f"    거래대금 {q['total_val']/1e12:,.2f}조 -> {p['total_val']/1e12:,.2f}조 "
              f"({dv/1e12:+,.2f}조)")
        if q["status"] == "OPEN" and p["status"] == "OPEN":
            ok = dv > 0
            print(f"    -> 장중 누적 {'확인됨' if ok else '안 됨 (!!)'}"
                  f"{'' if ok else ' — accumulatedTradingValue 가 실시간이 아니다'}")
        else:
            print(f"    (장중 두 시점이 아니라 누적 판정은 보류: "
                  f"{q['status']} -> {p['status']})")

    tag = p["run_at"][:19].replace(":", "").replace("-", "")
    fp = os.path.join(PROBE, f"probe_{tag}.json")
    json.dump(p, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print(f"  저장: {fp}")

    # 매매일 15:10 에 이 판정이 realtime 이어야 표본으로 쓸 수 있다
    if p["status"] == "OPEN":
        bad = p["source"] != "realtime" or (p["lag_min"] or 0) > 15
        print(f"  장중 판정: {'정상 — 매매일에 표본으로 쓸 수 있다' if not bad else '!! 문제 있음'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
