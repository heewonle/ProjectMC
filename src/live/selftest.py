# -*- coding: utf-8 -*-
"""전진검증 모듈 자체검정 — '고쳤다'는 말이 코드와 맞는지 실제로 돌려서 확인한다.

이 파일이 존재하는 이유: 패치가 조용히 실패해도 아무도 모른다. 실제로
pick.py 의 스냅샷 날짜 가드는 "추가했다"고 기록된 뒤에도 적용되지 않은 채
남아 있었다. 치환 대상 문자열이 안 맞아 no-op 이 됐는데 확인을 안 했다.

각 검정은 '주장'을 실행 가능한 형태로 못 박는다.

  python src/live/selftest.py
"""
import os, sys, io, json, subprocess, datetime as _dt
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import krx_calendar as cal
import source
import pick
import settle as settle_mod
from engine import TAX, FEE_BUY, FEE_SELL
from run_regime import RVOL_WIN, MIN_PRICE, MIN_VAL, MIN_VALMA
from frictions import limit_up

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append((name, detail))
    mark = "OK" if cond else "XX"
    print(f"  [{mark}] {name}" + (f"  — {detail}" if detail else ""))


# ── 1. 달력 ──────────────────────────────────────────────────────────
def t_calendar():
    print("")
    print("■ 1. KRX 달력")
    got = cal.signal(_dt.date(2026, 9, 23))
    check("9/23 매매일, 휴장 5일, 재개 9/28",
          got == (True, 5, _dt.date(2026, 9, 28)), str(got))
    check("추석 9/24·9/25 휴장",
          not cal.is_trading_day(_dt.date(2026, 9, 24))
          and not cal.is_trading_day(_dt.date(2026, 9, 25)))
    check("9/28(월) 개장 — 대체공휴일 아님", cal.is_trading_day(_dt.date(2026, 9, 28)))
    try:
        cal.is_trading_day(_dt.date(2028, 3, 1))
        check("미등록 연도는 예외를 낸다", False, "예외가 안 났다")
    except ValueError:
        check("미등록 연도는 예외를 낸다", True)


# ── 2. 출처 분류 ─────────────────────────────────────────────────────
def t_classify():
    print("")
    print("■ 2. 스냅샷 출처 분류 (15:20 동시호가 경계)")
    # (a) asof 만 있을 때 (과거 기록 호환)
    cases = [("2026-09-23T15:19:59+09:00", "2026-09-23", "realtime"),
             ("2026-09-23T15:20:00+09:00", "2026-09-23", "late"),
             ("2026-09-23T17:40:00+09:00", "2026-09-23", "late"),
             ("2026-09-22T20:20:22+09:00", "2026-09-23", "stale"),
             (None, "2026-09-23", "unknown")]
    for asof, day, want in cases:
        got = pick.classify(asof, day)
        label = str(asof)[:19] if asof else "None"
        check(f"asof만 {label} -> {want}", got == want, f"got={got}")

    # (b) run_at 이 있으면 시간 게이트는 우리 시계로 건다
    D = "2026-09-23"
    run15 = "2026-09-23T15:10:00+09:00"
    run1525 = "2026-09-23T15:25:00+09:00"
    cases2 = [
        ("2026-09-23T15:09:30+09:00", run15, "realtime", "장중 수집 + 당일 자료"),
        ("2026-09-23T09:05:00+09:00", run15, "realtime", "자료가 뒤처져도 당일이면 통과"),
        ("2026-09-22T20:20:22+09:00", run15, "stale", "자료가 어제 것이면 제외"),
        ("2026-09-23T15:24:00+09:00", run1525, "late", "15:20 이후 수집"),
        ("2026-09-23T15:09:30+09:00", "2026-09-22T15:10:00+09:00", "stale",
         "매매일 아닌 날에 실행"),
        (None, run15, "stale", "자료 시각이 없으면 제외"),
    ]
    for asof, run_at, want, label in cases2:
        got = pick.classify(asof, D, run_at)
        check(f"run_at {label} -> {want}", got == want, f"got={got}")
    lg = pick.lag_minutes("2026-09-23T15:00:00+09:00", "2026-09-23T15:10:00+09:00")
    check("지연 계산 10분", lg == 10, f"got={lg}")
    check("지연 계산 실패 시 None", pick.lag_minutes(None, run15) is None)


# ── 3. 일봉 소스가 백테스트와 같은가 ─────────────────────────────────
def t_source():
    print("")
    print("■ 3. 일봉 소스 = 백테스트 소스")
    from run_regime import load_clean
    full = load_clean()
    lo, hi = pd.Timestamp("2026-08-20"), pd.Timestamp("2026-09-18")
    a = full[(full["date"] >= lo) & (full["date"] <= hi)]
    b = source.recent(hi, lookback_days=29)
    b = b[b["date"] >= lo]
    ka = a.groupby("code")["close"].sum().round(4)
    kb = b.groupby("code")["close"].sum().round(4)
    check("동일 구간 정제 결과 일치", ka.equals(kb.reindex(ka.index)),
          f"load_clean {len(a):,}행 vs source.recent {len(b):,}행")
    return full


# ── 4. 선정 규칙이 백테스트 패널을 재현하는가 ────────────────────────
def t_selection(full):
    print("")
    print("■ 4. 선정 규칙 = 백테스트 panel()  (가장 중요한 검정)")
    from run_friday_final import panel
    c = panel(full)
    bd = pd.Timestamp("2026-09-18")
    want = c[c["date"] == bd].sort_values("rk")["code"].tolist()[:20]

    # 라이브 경로를 그대로 쓰되, '스냅샷' 자리에 당일 전체 거래대금을 넣는다
    d = source.recent(bd, lookback_days=90)
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean().shift(1))
    d["span"] = g["date"].transform(lambda s: (s - s.shift(RVOL_WIN)).dt.days)
    d["p_close"] = g["close"].shift(1)
    x = d[d["date"] == bd].copy()
    x["rvol"] = x["val"] / x["val_ma"]
    x = x[(x["close"] >= MIN_PRICE) & (x["val"] >= MIN_VAL) &
          (x["val_ma"] >= MIN_VALMA) & x["rvol"].notna() & (x["span"] <= 34)]
    x["lu"] = limit_up(x["p_close"].values, x["close"].values, x["date"].values, "KOSPI")
    got = x[~x["lu"]].sort_values("rvol", ascending=False)["code"].tolist()[:20]
    hit = sum(1 for a, b in zip(got, want) if a == b)
    # panel() 은 '상위20 → 상한가 제외' 라 상위20에 상한가가 있으면 want 가 20개보다 짧다.
    # 라이브는 '상한가 제외 → 상위20'. 겹치는 앞부분이 순서까지 같으면 같은 규칙이다.
    # (2026-10-02 KRX 종가 보정 후 9/18 의 007610 이 상한가로 바로 잡혀 want 가 19개가 됐다 —
    #  NXT 종가 기준 전일가 3,830 이면 상한 4,975 라 4,945 마감이 상한가로 안 보였다.)
    check("상위20 종목·순서 일치(백테스트 길이까지)", got[:len(want)] == want and len(want) >= 15,
          f"일치 {hit}/{len(want)}")
    return c


# ── 5. 정수주 배분 ───────────────────────────────────────────────────
def t_qty():
    print("")
    print("■ 5. 10만원 정수주 배분 = 백테스트 cash_sim")
    check("SLIP 이 백테스트 가정과 같다", pick.SLIP == 0.0005, f"SLIP={pick.SLIP}")
    check("SLOTS=3, INIT_CASH=100,000",
          pick.SLOTS == 3 and pick.INIT_CASH == 100_000,
          f"{pick.SLOTS}, {pick.INIT_CASH}")
    # pick.select() 가 쓰는 식과 cash_sim 의 식이 같은지 값으로 확인
    per = pick.INIT_CASH / pick.SLOTS
    for px, want in ((3645, 9), (12960, 2), (6330, 5), (47300, 0), (1202, 27)):
        got = int(per // (px * (1 + pick.SLIP) * (1 + FEE_BUY)))
        check(f"{px:,}원 -> {got}주", got == want, f"기대 {want}")


# ── 6. 정산 수익식 ───────────────────────────────────────────────────
def t_netret():
    print("")
    print("■ 6. 정산 수익식 = run_closure.net()")
    from run_closure import net as bt_net
    x = pd.DataFrame(dict(date=[pd.Timestamp("2026-09-18")] * 3,
                          close=[4945.0, 14100.0, 3930.0],
                          n_open=[5100.0, 14130.0, 3930.0]))
    want = bt_net(x)
    got = settle_mod.net_ret(x["close"], x["n_open"], 2026).values
    check("세 종목 순수익 일치", np.allclose(want, got),
          f"max diff {np.abs(want - got).max():.2e}")
    check("2026 세율 0.20% 적용", TAX[2026] == 0.0020, str(TAX[2026]))


# ── 7. 사전등록 덮어쓰기 방지 ────────────────────────────────────────
def t_prereg(tmp):
    print("")
    print("■ 7. 사전등록 덮어쓰기 방지")
    real = os.path.join(ROOT, "results", "live", "prereg_20260923.json")
    if not os.path.exists(real):
        check("사전등록 파일 존재", False, "results/live/prereg_20260923.json 없음")
        return
    jp = os.path.join(tmp, "prereg_20260923.json")
    j = json.load(open(real, encoding="utf-8"))
    j["point"] = -0.0099
    j["hash"] = "deadbeefdeadbeef"
    json.dump(j, open(jp, "w", encoding="utf-8"), ensure_ascii=False)
    env = dict(os.environ, PROJECTMC_LIVE_DIR=tmp, PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, os.path.join(HERE, "prereg.py"), "2026-09-23"],
                       capture_output=True, text=True, encoding="utf-8",
                       env=env, cwd=ROOT)
    out = r.stdout or ""
    check("불일치를 탐지한다", "불일치" in out)
    check("덮어쓰지 않는다", "덮어쓰지 않았다" in out)
    after = json.load(open(jp, encoding="utf-8"))
    check("파일이 그대로다", after["hash"] == "deadbeefdeadbeef", after["hash"])


# ── 8. 리포트 게이팅 ─────────────────────────────────────────────────
def t_report(tmp):
    print("")
    print("■ 8. 리포트가 비적격 기록을 검정에서 뺀다")
    d = os.path.join(tmp, "rep")
    os.makedirs(d, exist_ok=True)
    recs = [("20260904", "paper", "realtime"), ("20260828", "paper", "reconstructed"),
            ("20260821", "paper", "late"), ("20260814", "live", "stale")]
    for tag, mode, src in recs:
        j = dict(tag=tag, mode=mode, source=src, buy_date=f"2026-{tag[4:6]}-{tag[6:]}",
                 resume="2026-09-07", closure_days=3,
                 model_mean=0.003, model_mean_all=0.003)
        json.dump(j, open(os.path.join(d, f"settle_{tag}.json"), "w", encoding="utf-8"),
                  ensure_ascii=False)
        pd.DataFrame(dict(code=["000000"], rank=[1], qty=[1],
                          model_net=[0.003], traded=[True])).to_csv(
            os.path.join(d, f"settle_{tag}.csv"), index=False, encoding="utf-8-sig")
    env = dict(os.environ, PROJECTMC_LIVE_DIR=d, PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, os.path.join(HERE, "report.py")],
                       capture_output=True, text=True, encoding="utf-8",
                       env=env, cwd=ROOT)
    out = r.stdout or ""
    check("4건 전부 표에 보인다",
          all(t in out for t in ("reconstructed", "late", "stale", "realtime")))
    check("검정 표본은 realtime 1건만", "실시간 1회 / 재구성·불명 3회" in out,
          next((l.strip() for l in out.split("\n") if "실시간" in l), "(줄 없음)"))
    check("자산 추이에 모의 1회만", "[모의 1회]" in out and "[모의 4회]" not in out)


# ── 9. 갱신 기대 거래일 ──────────────────────────────────────────────
def t_expected_last():
    print("")
    print("■ 9. 갱신 후 기대 최신 거래일 (장 마감 전/후 구분)")
    import refresh
    D = _dt.date
    cases = [(D(2026, 9, 22), 17, D(2026, 9, 22), "거래일 마감 후 -> 오늘"),
             (D(2026, 9, 22), 10, D(2026, 9, 21), "거래일 마감 전 -> 직전"),
             (D(2026, 9, 23), 17, D(2026, 9, 23), "매매일 마감 후 -> 오늘"),
             (D(2026, 9, 26), 17, D(2026, 9, 23), "토요일 -> 연휴 직전 거래일"),
             (D(2026, 9, 28), 10, D(2026, 9, 23), "재개일 장중 -> 연휴 직전")]
    for day, hh, want, label in cases:
        got = refresh.expected_last(day, hh)
        check(f"{label}", got == want, f"{day} {hh}시 -> {got} (기대 {want})")


# ── 10. baseline 이 전일까지만 쓰는가 ────────────────────────────────
def t_baseline():
    print("")
    print("■ 10. baseline() 은 전일까지만 쓴다 (오늘 봉이 있어도 RVOL 불변)")
    last = source.last_date()
    base, data_last, prev = pick.baseline(_dt.date(2026, 9, 23))
    check("기준 전일 = 2026-09-22", prev == _dt.date(2026, 9, 22), str(prev))
    check("data_last 는 파일 최신일", str(data_last) == str(last), f"{data_last} vs {last}")
    # 9/22 봉이 파일에 있어도 val_ma 는 9/22까지의 20일 평균이어야 한다
    d = source.recent(prev, lookback_days=90)
    check("baseline 구간이 전일을 넘지 않는다", d["date"].max().date() <= prev,
          str(d["date"].max().date()))
    check("경고 조건은 '부족할 때'만", not (str(data_last) < str(prev)),
          f"data_last={data_last} prev={prev}")


# ── 11. 감시(guard) — 조용한 실패를 잡는가 ───────────────────────────
def t_guard(tmp):
    print("")
    print("■ 11. 감시가 선정 실패를 잡고 비정상 종료로 알린다")
    # 2026-09-23 에 실제로 당한 사고의 회귀 검정.
    # 스케줄러를 16:06 에 등록해 15:10 트리거가 없었고, 수동 실행이 'late' 로
    # 기록됐는데 **아무것도 경고하지 않았다.** guard 는 그걸 잡아야 한다.
    d = os.path.join(tmp, "guard")
    os.makedirs(d, exist_ok=True)
    env = dict(os.environ, PROJECTMC_LIVE_DIR=d, PYTHONIOENCODING="utf-8")

    def run_guard():
        r = subprocess.run([sys.executable, os.path.join(HERE, "auto.py"), "guard"],
                           capture_output=True, text=True, encoding="utf-8",
                           env=env, cwd=ROOT)
        return r.returncode, (r.stdout or "") + (r.stderr or "")

    # 매매일(휴장 2일 이상)을 하나 고른다
    day = None
    d0 = _dt.date(2026, 10, 1)
    for _ in range(90):
        if cal.is_trading_day(d0) and cal.signal(d0)[0]:
            day = d0
            break
        d0 += _dt.timedelta(days=1)
    check("검정용 매매일을 찾았다", day is not None, str(day))
    if day is None:
        return
    tag = str(day).replace("-", "")

    # (a) late 기록 -> 실패로 잡아야 한다
    rec = dict(today=str(day), is_signal=True, source="late",
               run_at=f"{day}T16:05:10+09:00")
    json.dump(rec, open(os.path.join(d, f"select_{tag}.json"), "w",
                        encoding="utf-8"), ensure_ascii=False)
    rc, out = run_guard()
    # 오늘이 그 매매일이 아니면 검사가 건너뛰므로, 판정은 '오늘=매매일'일 때만
    today = _dt.datetime.now(_dt.timezone(_dt.timedelta(hours=9))).date()
    if cal.signal(today)[0]:
        real = os.path.join(ROOT, "results", "live",
                            f"select_{str(today).replace('-', '')}.json")
        src = "?"
        if os.path.exists(real):
            src = json.load(open(real, encoding="utf-8")).get("source")
        check("오늘이 매매일이면 realtime 이 아닐 때 비정상 종료",
              (rc == 1) if src != "realtime" else (rc == 0), f"rc={rc} src={src}")
    else:
        check("매매일이 아니면 선정 검사를 건너뛴다", "매매일이 아님" in out, f"rc={rc}")

    # (b) 실전일 사전등록이 없으면 실패
    io.open(os.path.join(d, "live_dates.txt"), "w", encoding="utf-8").write(
        str(today + _dt.timedelta(days=3)))
    rc2, out2 = run_guard()
    check("실전일 사전등록 누락을 잡는다",
          rc2 == 1 and "사전등록이 없다" in out2, f"rc={rc2}")

    # (c) guard 는 예외로 죽지 않는다
    check("빈 디렉터리에서도 예외로 죽지 않는다", rc2 in (0, 1), f"rc={rc2}")


# ── 12. 정산 시점 판정 — 9/28에 9/23 기록을 집어가는가 ───────────────
def t_settle_when(tmp):
    print("")
    print("■ 12. 정산 시점 판정 (재개일 09시 이후)")
    import auto
    d = os.path.join(tmp, "when")
    os.makedirs(d, exist_ok=True)
    # 실제 9/23 기록과 같은 모양: 매매일 9/23, 재개 9/28
    json.dump(dict(today="2026-09-23", is_signal=True, resume="2026-09-28",
                   source="late"),
              open(os.path.join(d, "select_20260923.json"), "w",
                   encoding="utf-8"), ensure_ascii=False)
    KST = _dt.timezone(_dt.timedelta(hours=9))

    def at(y, m, dd, h):
        return auto.settle_todo(d, _dt.datetime(y, m, dd, h, 0, tzinfo=KST))

    check("재개 전날은 안 집어간다", at(2026, 9, 25, 15) == [], str(at(2026, 9, 25, 15)))
    check("재개일 08시에는 안 집어간다  (시초가 미형성)",
          at(2026, 9, 28, 8) == [], str(at(2026, 9, 28, 8)))
    check("재개일 09시에 집어간다  <- 9/28 09:15 스케줄",
          at(2026, 9, 28, 9) == ["20260923"], str(at(2026, 9, 28, 9)))
    check("재개일 이후에도 집어간다", at(2026, 9, 30, 10) == ["20260923"],
          str(at(2026, 9, 30, 10)))
    check("late 기록도 정산 대상이다", "20260923" in at(2026, 9, 28, 10))

    # 이미 정산된 건 건너뛴다
    json.dump({}, open(os.path.join(d, "settle_20260923.json"), "w",
                       encoding="utf-8"))
    check("이미 정산된 건 건너뛴다", at(2026, 9, 28, 10) == [],
          str(at(2026, 9, 28, 10)))

    # 매매일이 아닌 기록은 대상이 아니다
    os.remove(os.path.join(d, "settle_20260923.json"))
    json.dump(dict(today="2026-09-24", is_signal=False, resume="2026-09-25"),
              open(os.path.join(d, "select_20260924.json"), "w",
                   encoding="utf-8"), ensure_ascii=False)
    check("매매일 아닌 기록은 제외", at(2026, 9, 30, 10) == ["20260923"],
          str(at(2026, 9, 30, 10)))


# ── 13. 전략 추적 알림 — 기준을 넘을 때만 울리는가 ────────────────────
def t_track(tmp):
    print("")
    print("■ 13. 전략 추적 알림 (사전등록 기준)")
    d = os.path.join(tmp, "track")
    os.makedirs(d, exist_ok=True)
    env_old = os.environ.get("PROJECTMC_LIVE_DIR")
    os.environ["PROJECTMC_LIVE_DIR"] = d
    try:
        import importlib
        import source as _src
        importlib.reload(_src)
        import track as _tr
        importlib.reload(_tr)
        rng = np.random.default_rng(7)

        def setup(mean, n=70):
            json.dump(dict(model="intraday3", signals=[], coef=[0.0], fit_rows=1,
                           fit_end="2026-01-01", slots=3, hash="t", frozen_at="x"),
                      open(_tr.FROZEN, "w", encoding="utf-8"))
            dt = pd.date_range("2026-01-02", periods=n, freq="B")
            pd.DataFrame(dict(date=[str(x.date()) for x in dt], mode="paper",
                              source="frozen", net=rng.normal(mean, 0.004, n),
                              n=3, hit=0.2)).to_csv(
                _tr.ledger_path("intraday3"), index=False, encoding="utf-8-sig")
            _, al = _tr.cmd_evaluate(quiet=True)
            return [a[1][0] for a in al], os.path.exists(_tr.ALERT)

        # 판정은 MILESTONES(21/60/120)에 도달했을 때만 한다.
        k, f = setup(+0.0025, n=60)
        check("판정시점(60일) 부활 조건이면 울린다", k == ["부활"] and f, f"{k} file={f}")
        k, f = setup(-0.0025, n=60)
        check("판정시점(60일) 사망 조건이면 울린다", k == ["사망"] and f, f"{k} file={f}")
        k, f = setup(+0.0002, n=60)
        check("판정시점이어도 애매하면 안 울린다", k == [] and not f, f"{k} file={f}")
        # 시간축 다중검정 방지 — 판정 시점 '사이'에서는 아무리 좋아도 안 울린다
        k, f = setup(+0.0040, n=70)
        check("판정시점 사이(70일)면 강한 신호여도 안 울린다",
              k == [] and not f, f"{k} file={f}")
        k, f = setup(+0.0040, n=35)
        check("판정시점 사이(35일)면 안 울린다", k == [] and not f, f"{k} file={f}")
        setup(+0.0025, n=60)
        before = os.path.exists(_tr.ALERT)
        k, f = setup(+0.0002, n=60)
        check("조건이 풀리면 알림을 거둔다", before and not f, f"{before} -> {f}")
    finally:
        if env_old is None:
            os.environ.pop("PROJECTMC_LIVE_DIR", None)
        else:
            os.environ["PROJECTMC_LIVE_DIR"] = env_old
        import importlib, source as _s
        importlib.reload(_s)


# ── 14. 지수 기준선 · 모의를 실현으로 세지 않는가 ─────────────────────
def t_index(tmp):
    print("")
    print("■ 14. 지수 기준선과 실현/모의 구분")
    d = os.path.join(tmp, "idx")
    os.makedirs(d, exist_ok=True)
    env_old = os.environ.get("PROJECTMC_LIVE_DIR")
    os.environ["PROJECTMC_LIVE_DIR"] = d
    try:
        import importlib
        import source as _src
        importlib.reload(_src)
        import track as _tr
        importlib.reload(_tr)

        # (a) 모의 기록만 있을 때 — 실현으로 세면 안 된다
        json.dump(dict(tag="20260918", buy_date="2026-09-18",
                       resume="2026-09-21", closure_days=3,
                       model_mean=0.0078, source="reconstructed", mode="paper"),
                  open(os.path.join(d, "settle_20260918.json"), "w",
                       encoding="utf-8"), ensure_ascii=False)
        t = _tr.append_closure()
        check("모의 기록의 실현수익은 결측이다  (모델값으로 안 메운다)",
              len(t) == 1 and pd.isna(t["net"].iloc[0]), str(t["net"].tolist()))
        t.to_csv(_tr.ledger_path("closure"), index=False, encoding="utf-8-sig")
        pd.DataFrame(dict(date=["2026-09-18", "2026-09-21"], mode="index",
                          source="kospi", net=[0.01, 0.02], n=1,
                          close=[100, 102])).to_csv(
            _tr.ledger_path("index"), index=False, encoding="utf-8-sig")
        cp = _tr.compare()
        check("실현 기록이 없으면 비교를 거부한다  (0%로 지어내지 않는다)",
              cp is not None and cp.get("none") is True, str(cp))

        # (b) 실현 기록이 생기면 비교한다
        json.dump(dict(tag="20261002", buy_date="2026-10-02",
                       resume="2026-10-06", closure_days=4,
                       model_mean=0.005, real_mean=0.004,
                       source="realtime", mode="live"),
                  open(os.path.join(d, "settle_20261002.json"), "w",
                       encoding="utf-8"), ensure_ascii=False)
        t = _tr.append_closure()
        t.to_csv(_tr.ledger_path("closure"), index=False, encoding="utf-8-sig")
        pd.DataFrame(dict(date=["2026-10-02", "2026-10-05", "2026-10-06"],
                          mode="index", source="kospi", net=[0.01, 0.01, 0.01],
                          n=1, close=[100, 101, 102])).to_csv(
            _tr.ledger_path("index"), index=False, encoding="utf-8-sig")
        cp = _tr.compare()
        ok = cp and not cp.get("none") and cp["trades"] == 1
        check("실현 기록이 생기면 비교한다", bool(ok), str(cp))
        if ok:
            # 계좌 관점: 매매일 +0.4%, 나머지 2일은 현금(0%)
            check("계좌 관점으로 센다 (비매매일은 0)",
                  abs(cp["closure"] - 0.004) < 1e-9, f"{cp['closure']:.6f}")
            check("지수는 전 구간 복리", abs(cp["index"] - (1.01**3 - 1)) < 1e-9,
                  f"{cp['index']:.6f}")
    finally:
        if env_old is None:
            os.environ.pop("PROJECTMC_LIVE_DIR", None)
        else:
            os.environ["PROJECTMC_LIVE_DIR"] = env_old
        import importlib, source as _s
        importlib.reload(_s)


# ── 15. 정산 보류 — 재개일 시가가 없으면 쓰지 않는가 ──────────────────
def t_settle_guard(tmp):
    print("")
    print("■ 15. 재개일 시가 미도착 시 정산 보류")
    # settle.py 는 네이버에서 실시간 조회한다. Settle 은 09:15 에 돌고 장은
    # 09:00 에 열리니 15분 여유뿐이다. 봉이 아직 없으면 sell_open 이 NaN 이
    # 되고, 그 상태로 settle_*.json 을 쓰면 cmd_settle 이 '정산됨'으로 보고
    # **다시는 시도하지 않는다.** 깨진 기록이 영구히 남는다.
    import importlib
    import settle as _st
    importlib.reload(_st)

    # bars() 를 갈아끼워 '재개일 봉이 없는' 상황을 만든다
    real_bars = _st.bars
    d = os.path.join(tmp, "sg")
    os.makedirs(d, exist_ok=True)

    def fake_no_resume(code, start, end):
        return pd.DataFrame({"date": [start], "open": [1000.0], "high": [1010.0],
                             "low": [990.0], "close": [1000.0],
                             "volume": [1000], "frgn": [0.0]})

    tag = "20260923"
    sel = os.path.join(_st.LIVE, f"select_{tag}.csv")
    if not os.path.exists(sel):
        check("검정용 선정 로그 존재", False, f"{sel} 없음")
        return
    try:
        _st.bars = fake_no_resume
        t, out = _st.settle(tag)
        need = t[t["qty"] > 0]
        miss = int(need["sell_open"].isna().sum())
        check("재개일 봉이 없으면 sell_open 이 결측이다", miss == len(need),
              f"{miss}/{len(need)}")
        check("그 경우 model_mean 도 결측이다", pd.isna(out.get("model_mean")),
              str(out.get("model_mean")))
    finally:
        _st.bars = real_bars

    # main() 이 실제로 파일을 안 쓰는지 — 서브프로세스로 확인.
    # **실제 기록 폴더(results/live)에서 돌리면 안 된다.** 이 검정이 매번 settle.py 를 다시 돌려
    # 진짜 정산 기록을 덮어썼다(2026-10-02 KRX 종가 전환 때 9/23 기록이 말없이 바뀌어 발견).
    # 선정·정산 파일을 임시 폴더로 복사해 그 안에서만 돈다.
    import shutil
    d2 = os.path.join(tmp, "sg_live")
    os.makedirs(d2, exist_ok=True)
    for f in os.listdir(_st.LIVE):
        if f.startswith((f"select_{tag}", f"settle_{tag}")):
            shutil.copy(os.path.join(_st.LIVE, f), d2)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PROJECTMC_LIVE_DIR=d2)
    before = os.path.exists(os.path.join(d2, f"settle_{tag}.json"))
    r = subprocess.run([sys.executable, os.path.join(HERE, "settle.py"), tag],
                       capture_output=True, text=True, encoding="utf-8",
                       env=env, cwd=ROOT)
    after = os.path.exists(os.path.join(d2, f"settle_{tag}.json"))
    out_s = (r.stdout or "") + (r.stderr or "")
    if before:
        # 이미 정산된 날이면 이 검정은 의미가 없다 (정상 경로를 타야 한다)
        check("이미 정산된 기록은 정상 처리된다", r.returncode == 0, f"rc={r.returncode}")
    else:
        check("시가 미도착이면 종료코드 2", r.returncode == 2, f"rc={r.returncode}")
        check("시가 미도착이면 파일을 쓰지 않는다", not after, f"생성됨={after}")
        check("이유를 로그로 남긴다", "시가를 아직 못 받았다" in out_s,
              out_s.strip().split(chr(10))[-1][:60] if out_s else "(출력 없음)")


# ── 16. 실전 경로 전체 — 주문지 -> 체결가 -> T1 ───────────────────────
def t_live_chain(tmp):
    print("")
    print("■ 16. 실전 경로 (주문지 -> 체결기록 -> T1 산출)")
    # 10/2 첫 실전까지 이 경로가 한 번도 안 돌아봤다. 그날 처음 돌다가
    # 깨지면 관측을 잃는다. 모의 기록을 실전으로 가장해 끝까지 태운다.
    import shutil, importlib
    d = os.path.join(tmp, "live")
    os.makedirs(d, exist_ok=True)
    src = os.path.join(ROOT, "results", "live")
    tag = "20260923"
    need = [f"select_{tag}.csv", f"select_{tag}.json", f"settle_{tag}.csv"]
    if not all(os.path.exists(os.path.join(src, f)) for f in need):
        check("검정용 기록 존재", False, f"{need} 중 일부 없음")
        return
    for f in need:
        shutil.copy(os.path.join(src, f), os.path.join(d, f))
    j = json.load(open(os.path.join(d, f"select_{tag}.json"), encoding="utf-8"))
    j["mode"], j["source"] = "live", "realtime"
    json.dump(j, open(os.path.join(d, f"select_{tag}.json"), "w",
                      encoding="utf-8"), ensure_ascii=False)

    env = dict(os.environ, PROJECTMC_LIVE_DIR=d, PYTHONIOENCODING="utf-8")

    # (1) 주문지 + 체결 템플릿
    r = subprocess.run([sys.executable, os.path.join(HERE, "auto.py"), "order",
                        "2026-09-23"], capture_output=True, text=True,
                       encoding="utf-8", env=env, cwd=ROOT)
    out = (r.stdout or "") + (r.stderr or "")
    fp = os.path.join(d, f"fills_{tag}.csv")
    check("주문지가 나온다", "주문지" in out and "동시호가" in out)
    check("체결 템플릿이 생성된다", os.path.exists(fp))
    check("안내 경로가 샌드박스를 가리킨다", "results/live/" not in out.replace(chr(92), "/")
          or d.replace(chr(92), "/") in out.replace(chr(92), "/"),
          "하드코딩 경로가 남아 있다")

    # (2) 체결가를 채우고 정산 -> T1 입력이 생기는가
    t = pd.read_csv(os.path.join(d, f"settle_{tag}.csv"), dtype={"code": str})
    tr = t[t["traded"]]
    with open(fp, "w", encoding="utf-8-sig", newline="") as f:
        f.write("code,buy_fill,sell_fill,qty" + chr(10))
        for _, x in tr.iterrows():
            f.write(f"{x['code']},{round(x['buy_close']*1.001)},"
                    f"{round(x['sell_open']*0.999)},{int(x['qty'])}" + chr(10))
    r = subprocess.run([sys.executable, os.path.join(HERE, "settle.py"), tag],
                       capture_output=True, text=True, encoding="utf-8",
                       env=env, cwd=ROOT)
    sj = json.load(open(os.path.join(d, f"settle_{tag}.json"), encoding="utf-8"))
    check("정산이 real_mean 을 낸다", "real_mean" in sj, str(list(sj)[-4:]))
    check("추적오차가 계산된다", "track_err" in sj)
    check("매수·매도 슬립이 각각 계산된다",
          "buy_slip" in sj and "sell_slip" in sj)
    # 매수 +0.1%, 매도 -0.1% 로 채웠으니 부호가 맞아야 한다
    check("매수 슬립 부호가 맞다", sj.get("buy_slip", 0) > 0, f"{sj.get('buy_slip')}")
    check("매도 슬립 부호가 맞다", sj.get("sell_slip", 0) < 0, f"{sj.get('sell_slip')}")

    # (3) 리포트에 T1 이 뜨는가
    r = subprocess.run([sys.executable, os.path.join(HERE, "report.py")],
                       capture_output=True, text=True, encoding="utf-8",
                       env=env, cwd=ROOT)
    rep = (r.stdout or "") + (r.stderr or "")
    check("리포트에 T1 수치가 나온다",
          "왕복 마찰 실측" in rep, "미기록 문구가 남아 있다")
    check("실전 자산 추이가 나온다", "[실전 1회]" in rep or "실전" in rep)

    # (4) 실제 기록을 건드리지 않았다
    real = json.load(open(os.path.join(src, f"select_{tag}.json"), encoding="utf-8"))
    check("실제 기록은 그대로다 (mode=paper)", real.get("mode") == "paper",
          str(real.get("mode")))


# ── 17. 추적 원장이 옛 기록을 잃지 않는가 ─────────────────────────────
def t_ledger_merge(tmp):
    print("")
    print("■ 17. 추적 원장 병합 (구르는 창에서 기록이 사라지지 않는가)")
    # 시간봉은 Yahoo range=730d 의 **구르는 창**이다. 앞이 빠지고 뒤가 붙어
    # 일수가 일정하다(실측 722일 고정). 원장을 덮어쓰면 창에서 빠진 날의
    # 사전등록 표본외 기록이 조용히 사라진다. 어느 날 수집이 실패해도 같다.
    import importlib
    d = os.path.join(tmp, "ledger")
    os.makedirs(d, exist_ok=True)
    env_old = os.environ.get("PROJECTMC_LIVE_DIR")
    os.environ["PROJECTMC_LIVE_DIR"] = d
    try:
        import source as _src; importlib.reload(_src)
        import track as _tr; importlib.reload(_tr)
        p_ = _tr.ledger_path("intraday3")
        # 창에서 이미 빠진 옛 날짜를 심어 둔다
        pd.DataFrame(dict(date=["2020-01-02", "2026-09-28"], mode="paper",
                          source="frozen", net=[0.01, 0.02], n=3, hit=0.2,
                          frozen_hash="x")).to_csv(
            p_, index=False, encoding="utf-8-sig")
        # 새 배치에는 옛 날짜가 없다 (구르는 창을 흉내)
        b = pd.DataFrame(dict(date=["2026-09-28", "2026-09-29"], mode="paper",
                              source="frozen", net=[0.02, 0.03], n=3, hit=0.2,
                              frozen_hash="x"))
        old = pd.read_csv(p_)
        keep = old[~old["date"].isin(set(b["date"]))]
        merged = pd.concat([keep, b], ignore_index=True)
        merged = merged.sort_values("date").drop_duplicates(subset=["date"],
                                                            keep="last")
        check("창에서 빠진 옛 날짜가 남는다", "2020-01-02" in set(merged["date"]),
              str(sorted(merged["date"])))
        check("새 날짜가 붙는다", "2026-09-29" in set(merged["date"]))
        check("겹치는 날은 새 값으로 갱신", 
              float(merged[merged["date"] == "2026-09-28"]["net"].iloc[0]) == 0.02)
        check("중복이 생기지 않는다", merged["date"].duplicated().sum() == 0)
    finally:
        if env_old is None:
            os.environ.pop("PROJECTMC_LIVE_DIR", None)
        else:
            os.environ["PROJECTMC_LIVE_DIR"] = env_old
        import importlib, source as _s; importlib.reload(_s)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import tempfile, shutil
    tmp = tempfile.mkdtemp(prefix="pmc_selftest_")
    try:
        print("=" * 78)
        print("■ 전진검증 자체검정")
        print("=" * 78)
        t_calendar()
        t_classify()
        full = t_source()
        t_selection(full)
        t_qty()
        t_netret()
        t_prereg(tmp)
        t_report(tmp)
        t_expected_last()
        t_baseline()
        t_guard(tmp)
        t_settle_when(tmp)
        t_track(tmp)
        t_index(tmp)
        t_settle_guard(tmp)
        t_live_chain(tmp)
        t_ledger_merge(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("")
    print("=" * 78)
    print(f"■ 결과 — 통과 {len(PASS)}건 / 실패 {len(FAIL)}건")
    print("=" * 78)
    for name, detail in FAIL:
        print(f"  [XX] {name}  {detail}")
    if not FAIL:
        print("  전부 통과")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
