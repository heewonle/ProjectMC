# -*- coding: utf-8 -*-
"""정산 — 재개일 시가로 청산 결과를 확정하고 백테스트 기대치와 대조한다.

재개일 09:10 이후에 실행한다.  python src/live/settle.py 20260923

두 가지를 동시에 기록한다.
  (A) 모델 결과 : 매수일 종가 → 재개일 시가. 백테스트가 가정한 그대로.
  (B) 실제 결과 : results/live/fills_<매매일>.csv 에 실제 체결가를 적어두면
                  (A)와의 차이를 '체결 충실도'로 분해한다. 없으면 (A)만.

fills 파일 형식 (직접 작성 또는 증권사 체결내역 복사):
  code,buy_fill,sell_fill,qty
  223250,3645,3700,9
"""
import os, sys, re, json, datetime as _dt
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get, RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
import krx_calendar as cal
import source
import krx_close

LIVE = source.LIVE
URL = "https://api.finance.naver.com/siseJson.naver"
ROW = re.compile(r'\["(\d{8})",\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*(\d+),\s*([\d.\-]+)\]')
SLIP = 0.0005


def bars(code, start, end):
    r = get(URL, params={"symbol": code, "requestType": 1, "startTime": start,
                         "endTime": end, "timeframe": "day"})
    rows = ROW.findall(r.text)
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume", "frgn"])
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def net_ret(buy_px, sell_px, year, slip=SLIP):
    tax = TAX.get(year, 0.0020)
    b = buy_px * (1 + slip) * (1 + FEE_BUY)
    s = sell_px * (1 - slip) * (1 - FEE_SELL - tax)
    return s / b - 1


def settle(tag):
    d0 = _dt.date.fromisoformat(f"{tag[:4]}-{tag[4:6]}-{tag[6:]}")
    resume = cal.next_trading_day(d0)
    pool = pd.read_csv(os.path.join(LIVE, f"select_{tag}.csv"), dtype={"code": str})
    pool["code"] = pool["code"].str.zfill(6)
    meta = json.load(open(os.path.join(LIVE, f"select_{tag}.json"), encoding="utf-8"))

    s, e = d0.strftime("%Y%m%d"), resume.strftime("%Y%m%d")
    recs = []
    for _, r in pool.iterrows():
        b = bars(r["code"], s, e)
        row = dict(code=r["code"], name=r["name"], rank=r["rank"], qty=r["qty"],
                   pick_price=r["price"], rvol=r["rvol"])
        hit_b = b[b["date"] == s]
        hit_s = b[b["date"] == e]
        # 종가는 KRX 종가 단일가(Yahoo)로. 네이버 일봉 종가는 2026-09-14부터 NXT 애프터마켓
        # 최종가라 '동시호가에 샀다면' 의 기준이 될 수 없다(krx_close.py). 시가는 네이버 = KRX 시가.
        try:
            kb = krx_close.krx_bars(r["code"], s, e)
        except Exception:
            kb = {}
        nv_close = float(hit_b["close"].iloc[0]) if len(hit_b) else np.nan
        row["buy_close"] = kb.get(s, nv_close)
        row["close_src"] = "krx" if s in kb else "naver_nxt"
        row["buy_close_naver"] = nv_close
        row["sell_open"] = float(hit_s["open"].iloc[0]) if len(hit_s) else np.nan
        row["resume_close"] = kb.get(e, float(hit_s["close"].iloc[0]) if len(hit_s) else np.nan)
        recs.append(row)
    t = pd.DataFrame(recs)
    t["model_net"] = net_ret(t["buy_close"], t["sell_open"], d0.year)
    # 15:20 선정가 대비 종가가 얼마나 움직였나 = 선정 시점 정보의 실행 오차
    t["close_drift"] = t["buy_close"] / t["pick_price"] - 1

    fp = os.path.join(LIVE, f"fills_{tag}.csv")
    if os.path.exists(fp):
        f = pd.read_csv(fp, dtype={"code": str})
        f["code"] = f["code"].str.zfill(6)
        t = t.merge(f, on="code", how="left", suffixes=("", "_f"))
        if "qty_f" in t:
            t["qty"] = t["qty_f"].fillna(t["qty"])
        t["real_net"] = net_ret(t["buy_fill"], t["sell_fill"], d0.year, slip=0.0)
        t["buy_slip"] = t["buy_fill"] / t["buy_close"] - 1
        t["sell_slip"] = t["sell_fill"] / t["sell_open"] - 1
        t["track_err"] = t["real_net"] - t["model_net"]
    t["traded"] = t["qty"] > 0
    out = dict(tag=tag, buy_date=str(d0), resume=str(resume),
               mode=meta.get("mode", "paper"),
               source=meta.get("source", "reconstructed"),
               closure_days=meta.get("closure_days"),
               close_src=("krx" if (t["close_src"] == "krx").all() else
                          "mixed" if (t["close_src"] == "krx").any() else "naver_nxt"),
               model_mean=float(t.loc[t["traded"], "model_net"].mean()),
               model_mean_all=float(t["model_net"].mean()))
    if "real_net" in t:
        out["real_mean"] = float(t.loc[t["traded"], "real_net"].mean())
        out["track_err"] = float(t.loc[t["traded"], "track_err"].mean())
        out["buy_slip"] = float(t.loc[t["traded"], "buy_slip"].mean())
        out["sell_slip"] = float(t.loc[t["traded"], "sell_slip"].mean())
    return t, out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tag = sys.argv[1] if len(sys.argv) > 1 else None
    if not tag:
        c = sorted(f for f in os.listdir(LIVE) if f.startswith("select_") and f.endswith(".csv"))
        if not c:
            print("선정 로그가 없다. 먼저 src/live/pick.py 를 실행할 것.")
            return
        tag = c[-1][7:15]
    t, out = settle(tag)

    # ── 재개일 시가가 없으면 정산하지 않는다 ─────────────────────────
    # bars() 는 네이버에서 실시간 조회하는데, 장 시작 전이나 데이터 지연이
    # 있으면 재개일 봉이 아직 없다. 그러면 sell_open 이 NaN 이 되고
    # model_net 도 NaN 이 된다. **그 상태로 settle_*.json 을 쓰면
    # cmd_settle 이 '이미 정산됨'으로 보고 다시는 시도하지 않는다** —
    # 깨진 기록이 영구히 남는다.
    #
    # Settle 은 09:15 에 돌고 장은 09:00 에 열린다. 15분 여유뿐이라
    # 실제로 걸릴 수 있는 구간이다. 그래서 쓰기 전에 막는다.
    need = t[t["qty"] > 0] if "qty" in t else t
    miss = need["sell_open"].isna().sum() if len(need) else 0
    if miss or (len(need) and pd.isna(out.get("model_mean"))):
        print(f"!! 재개일({out['resume']}) 시가를 아직 못 받았다 "
              f"(매수 {len(need)}종목 중 {miss}종목 결측).")
        print("   정산을 **쓰지 않고** 끝낸다. 다음 실행에서 다시 시도한다.")
        print("   (여기서 파일을 쓰면 '정산됨'으로 표시돼 영구히 재시도가 막힌다)")
        return 2

    pd.set_option("display.width", 200, "display.unicode.east_asian_width", True)
    print("=" * 78)
    print(f"■ 정산  매수 {out['buy_date']} → 매도 {out['resume']} "
          f"(휴장 {out['closure_days']}일) [{'실전' if out['mode']=='live' else '모의'}]")
    print("=" * 78)
    cols = [c for c in ["rank", "code", "name", "qty", "pick_price", "buy_close",
                        "close_drift", "sell_open", "model_net", "buy_fill", "sell_fill",
                        "real_net", "track_err"] if c in t]
    v = t[cols].copy()
    for c in ("close_drift", "model_net", "real_net", "track_err"):
        if c in v:
            v[c] = (v[c] * 100).round(3)
    print(v.to_string(index=False))
    print(f"\n  실매수분 모델수익 평균 {out['model_mean']*100:+.3f}%  "
          f"(상위20 전체 {out['model_mean_all']*100:+.3f}%)")
    if "real_mean" in out:
        print(f"  실제 수익 평균       {out['real_mean']*100:+.3f}%")
        print(f"  추적오차             {out['track_err']*100:+.3f}%p  "
              f"(매수 {out['buy_slip']*100:+.3f}% / 매도 {out['sell_slip']*100:+.3f}%)")
    t.to_csv(os.path.join(LIVE, f"settle_{tag}.csv"), index=False, encoding="utf-8-sig")
    json.dump(out, open(os.path.join(LIVE, f"settle_{tag}.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    # 실제 저장 경로를 찍는다. PROJECTMC_LIVE_DIR 로 샌드박스에 돌릴 때
    # "results/live/..." 라고 나오면 실제 기록을 덮은 줄 알고 놀란다.
    print(f"\n  저장: {os.path.join(LIVE, f'settle_{tag}.csv')}")


if __name__ == "__main__":
    # 반환값을 종료코드로 넘긴다. 2 = 재개일 시가 미도착(정산 보류).
    sys.exit(main() or 0)
