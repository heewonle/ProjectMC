# -*- coding: utf-8 -*-
"""증명 현황 보고서 — results/proof/STATUS.md (매일 갱신, 주 1회 GitHub 커밋).

각 주장이 사전등록 기준 대비 어디쯤 왔는지만 보여준다. **판정 시점 전에는 판정하지 않는다** —
누적값은 보여주되 '재현/반증' 은 미리 정한 관측 수에 도달했을 때만 찍는다.
"""
import os, sys, json, glob, datetime as _dt
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import ledger as L          # noqa: E402

LIVE = os.path.join(ROOT, "results", "live")
KST = _dt.timezone(_dt.timedelta(hours=9))


def verdict(x, sign, n_dec):
    x = pd.Series(x).dropna()
    n = len(x)
    if n == 0:
        return n, None, None, "관측 없음"
    m = float(x.mean())
    t = m / x.std() * np.sqrt(n) * sign if n > 1 and x.std() > 0 else float("nan")
    if n < n_dec:
        return n, m, t, f"측정 중 ({n}/{n_dec})"
    if t >= 1.65:
        return n, m, t, "**재현**"
    if t <= -1.65:
        return n, m, t, "**반증**"
    return n, m, t, "보류(판정 시점 도달, 기준 미달)"


def fmt(v, pct=False, d=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v*100:+.2f}%" if pct else f"{v:+.{d}f}"


def track_a():
    out = ["## 트랙 A — 코어-위성 실전 체결", ""]
    pre = sorted(glob.glob(os.path.join(LIVE, "prereg_*.json")))
    th = json.load(open(pre[-1], encoding="utf-8")).get("thresholds", {}) if pre else {}
    out.append(f"사전등록 기준(`{os.path.basename(pre[-1]) if pre else '-'}`): " +
               ", ".join(f"{k} {v}" for k, v in th.items()))
    out += ["", "| 매매일 | 모드 | 출처 | 휴장 | 모델 수익 | 실제 수익 | 매수 슬리피지 | 추적오차 | 종가 출처 |",
            "|---|---|---|---|---|---|---|---|---|"]
    n_live = n_rt = 0
    for p in sorted(glob.glob(os.path.join(LIVE, "settle_*.json"))):
        if p.endswith("_naver_nxt.json"):
            continue
        j = json.load(open(p, encoding="utf-8"))
        if j.get("mode") == "live" and j.get("source") == "realtime" and "real_mean" in j:
            n_live += 1
        if j.get("source") == "realtime":
            n_rt += 1
        rv = " (정정)" if j.get("recomputed") else ""
        out.append(f"| {j.get('buy_date')} | {j.get('mode')} | {j.get('source')} | {j.get('closure_days')} | "
                   f"{fmt(j.get('model_mean'), True)}{rv} | {fmt(j.get('real_mean'), True)} | "
                   f"{fmt(j.get('buy_slip'), True)} | {fmt(j.get('track_err'), True)} | {j.get('close_src', 'naver_nxt')} |")
    pending = [os.path.basename(p)[7:15] for p in glob.glob(os.path.join(LIVE, "select_*.json"))
               if not os.path.exists(os.path.join(LIVE, f"settle_{os.path.basename(p)[7:15]}.json"))]
    lv = os.path.join(LIVE, "live_dates.txt")
    live_on = any(l.split("#")[0].strip() for l in open(lv, encoding="utf-8")) if os.path.exists(lv) else False
    out += ["",
            ("**기록 전용 운영 중** (실제 매매 없음 — RESEARCH_PLAN.md '기록 전용 운영'). "
             "T1 체결 충실도·T3 추적오차는 실주문이 생길 때까지 **보류**." if not live_on and n_live == 0 else
             f"실전·실시간·체결 기록이 있는 회차: **{n_live}** — T1 판정 5회차, T3 판정 9회차"),
            f"실시간 선정 회차(T2 선정 재현성 대상): **{n_rt}** / 판정 5회차"
            + (f" · 정산 대기: {', '.join(sorted(pending))}" if pending else ""), ""]
    return out + bot_vs_manual()


def bot_vs_manual(k=3):
    """같은 날 수동 선정(15:10)과 토스 봇 선정(15:12)의 상위 k 겹침 — 자동매매 경로가 연구 규칙을 재현하는지."""
    p = os.path.join(ROOT, "results", "autotrade", "ledger.jsonl")
    if not os.path.exists(p):
        return []
    bot = {}
    for l in open(p, encoding="utf-8"):
        if '"core-candidates"' in l:
            e = json.loads(l)
            bot[e["ts"][:10]] = e.get("top") or []
    rows = ["| 날짜 | 수동 상위 | 봇 상위 | 상위3 겹침 |", "|---|---|---|---|"]
    for d, top in sorted(bot.items()):
        f = os.path.join(LIVE, f"select_{d.replace('-', '')}.csv")
        if not os.path.exists(f):
            continue
        man = pd.read_csv(f, dtype={"code": str})["code"].str.zfill(6).tolist()
        ov = len(set(man[:k]) & set(top[:k])) / k
        rows.append(f"| {d} | {', '.join(man[:k])} | {', '.join(top[:k])} | {ov:.2f} |")
    if len(rows) == 2:
        return []
    return ["수동 선정 vs 토스 봇 선정 (사전등록 T2 기준 상위3 겹침 ≥ 0.67):", ""] + rows + [""]


def track_b():
    out = ["## 트랙 B — 재무 신호 실시간 적중", ""]
    pb = os.path.join(L.DIR, "prereg_B.json")
    if not os.path.exists(pb):
        return out + ["사전등록 없음", ""]
    pre = json.load(open(pb, encoding="utf-8"))
    ev = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(os.path.join(L.DIR, "trackB", "eval_*.json")))]
    snaps = sorted(glob.glob(os.path.join(L.DIR, "trackB", "scores_*.json")))
    out.append(f"스냅샷 {len(snaps)}개, 평가 완료 {len(ev)}개월. 사전등록 sha256 `{open(pb + '.sha256').read().strip()[:16]}…`")
    out += ["", "| 주장 | 내용 | 과거 평균 | 실시간 평균 | t(예측 방향) | 상태 |", "|---|---|---|---|---|---|"]
    df = pd.DataFrame(ev)
    for c in pre["claims"]:
        x = df[c["metric"]] if len(df) and c["metric"] in df else []
        n, m, t, st = verdict(x, c["predicted_sign"], c["decide_at_n"])
        pct = c["metric"].startswith("top50")
        out.append(f"| {c['id']} | {c['claim']} | {fmt(c['hist_mean'], pct)} | {fmt(m, pct)} | {fmt(t, d=2)} | {st} |")
    if len(df):
        out += ["", "| 구성월 | 결과일 | 출처 | 상위50−유니버스 | IC 합산 | IC 저평가 | IC 성장 | IC 안정 | IC 시장관심 |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in ev:
            out.append(f"| {r['ym']} | {r['outcome_date']} | {r.get('source')} | {fmt(r['top50_minus_uni'], True)} | "
                       f"{fmt(r['ic_BCD'])} | {fmt(r['ic_LD'])} | {fmt(r['ic_LC'])} | {fmt(r['ic_LB'])} | {fmt(r['ic_LA'])} |")
    return out + [""]


def track_c():
    out = ["## 트랙 C — 대조군 (안 통한다는 결론)", ""]
    p = os.path.join(LIVE, "track_intraday3.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        # source='frozen' 은 '고정된 계수로 계산' 이라는 뜻이라 모든 행에 붙는다.
        # 전진(사후정보 없는) 구간은 계수를 고정한 시각 이후의 날짜다.
        fz = os.path.join(LIVE, "track_frozen.json")
        since = json.load(open(fz, encoding="utf-8")).get("frozen_at", "")[:10] if os.path.exists(fz) else "9999"
        f = d[d["date"] > since]
        out.append(f"- **C1 장중 복합신호** (src/live/track.py, 판정 21/60/120거래일): 전진 {len(f)}일, "
                   f"일평균 {fmt(f['net'].mean() if len(f) else None, True)} — 예측: 음수")
    q = os.path.join(L.DIR, "trackC", "us_chase.csv")
    n, m, t, st = verdict(pd.read_csv(q)["net"] if os.path.exists(q) else [], -1, 100)
    out.append(f"- **C2 미국 +1% 다음날 ETF 추격**: {n}회, 회당 {fmt(m, True)} — 예측: 음수(과거 −0.097%), 100회째 판정. 상태: {st}")
    return out + [""]


def bots():
    out = ["## 자동매매 봇", ""]
    for name, f in (("토스 코어-위성", "ledger.jsonl"), ("토스 재무+지수", "fund_ledger.jsonl")):
        p = os.path.join(ROOT, "results", "autotrade", f)
        if not os.path.exists(p):
            out.append(f"- {name}: 기록 없음")
            continue
        lines = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        orders = [l for l in lines if l.get("event") == "order"]
        modes = sorted({l.get("mode") for l in lines})
        out.append(f"- {name}: 이벤트 {len(lines)}건, 주문 {len(orders)}건, 모드 {modes}, 마지막 {lines[-1].get('ts') if lines else '-'}")
    return out + [""]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ok, bad, n = L.verify()
    now = _dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M")
    lines = [f"# 증명 현황 — {now}", "",
             "> 계획: [RESEARCH_PLAN.md](../../RESEARCH_PLAN.md) · 장부 `ledger.jsonl` · 매일 18시 자동 갱신, 주 1회 커밋",
             f"> 증명 장부 {n}건, 해시 사슬 **{'정상' if ok else f'깨짐(seq {bad})'}**", ""]
    lines += track_a() + track_b() + track_c() + bots()
    lines += ["---", "판정 규칙: 미리 정한 관측 수에서 한 번만 판정한다. 그 전 숫자는 참고용이다(시간축 다중검정 방지)."]
    path = os.path.join(L.DIR, "STATUS.md")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"증명 현황 갱신: {path}")


if __name__ == "__main__":
    main()
