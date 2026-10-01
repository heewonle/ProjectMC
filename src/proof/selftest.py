# -*- coding: utf-8 -*-
"""증명 시스템 자체 검사 — 장부가 조용히 틀리면 증명 전체가 무너진다.

    python src/proof/selftest.py
"""
import os, sys, json, tempfile, importlib, datetime as _dt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (HERE, os.path.join(ROOT, "src"), os.path.join(ROOT, "src", "live")):
    sys.path.insert(0, p)
import pandas as pd

R = []


def check(name, cond, detail=""):
    R.append((name, bool(cond)))
    print(("  [OK] " if cond else "  [XX] ") + name + (f"  — {detail}" if detail else ""))


def t_ledger(tmp):
    print("■ 1. 장부")
    os.environ["PROJECTMC_PROOF_DIR"] = tmp
    import ledger as L
    importlib.reload(L)
    it = lambda v: dict(track="A", system="t", kind="k", key="A:t:1", mode="paper", source="realtime", payload={"v": v})
    check("처음 넣으면 1건", L.append([it(1)]) == 1)
    check("같은 내용은 다시 안 붙는다", L.append([it(1)]) == 0)
    check("내용이 바뀌면 정정으로 붙는다", L.append([it(2)]) == 1 and L.read()[-1]["revises"] == L.read()[0]["hash"])
    check("해시 사슬 정상", L.verify()[0])
    lines = open(L.PATH, encoding="utf-8").read().splitlines()
    lines[0] = lines[0].replace('"v":1', '"v":9')
    open(L.PATH, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    ok, bad, _ = L.verify()
    check("레코드를 고치면 그 지점을 찾는다", (not ok) and bad == 1, f"seq {bad}")
    try:
        L.append([dict(it(3), key="A:t:2")])
        check("깨진 장부에는 이어 쓰지 않는다", False)
    except RuntimeError:
        check("깨진 장부에는 이어 쓰지 않는다", True)
    del os.environ["PROJECTMC_PROOF_DIR"]
    importlib.reload(L)


def t_verdict():
    print("■ 2. 판정 규칙")
    import status as RP
    n, m, t, st = RP.verdict([0.1, 0.12, 0.08], +1, 12)
    check("판정 시점 전에는 판정하지 않는다", st.startswith("측정 중"), st)
    n, m, t, st = RP.verdict([0.05 + 0.01 * (i % 3) for i in range(12)], +1, 12)
    check("예측 방향으로 t≥1.65 → 재현", "재현" in st, st)
    n, m, t, st = RP.verdict([-0.05 - 0.01 * (i % 3) for i in range(12)], +1, 12)
    check("반대 방향으로 강하면 → 반증", "반증" in st, st)
    n, m, t, st = RP.verdict([-0.05 - 0.01 * (i % 3) for i in range(12)], -1, 12)
    check("음수 예측(시장 관심)은 음수 관측이 재현", "재현" in st, st)


def t_controls():
    print("■ 3. 대조군 날짜 대응")
    import controls as C
    us = pd.Series([0.02, 0.005, 0.015], index=pd.to_datetime(["2026-09-29", "2026-09-30", "2026-10-01"]))
    s = C.signals(us, pd.to_datetime(["2026-09-30", "2026-10-01", "2026-10-02"]))
    check("한국 D 는 D 보다 앞선 미국 세션을 본다(같은 날짜 미국 세션은 아직 안 열렸다)",
          list(s.index.strftime("%m-%d")) == ["09-30", "10-02"], str(list(s.index.strftime("%m-%d"))))


def t_publish():
    print("■ 4. 주간 커밋 시점")
    import publish as P
    check("2026-10-02(금) 은 주 마지막 거래일", P.week_end(_dt.date(2026, 10, 2)))
    check("2026-10-01(목) 은 아니다", not P.week_end(_dt.date(2026, 10, 1)))
    check("커밋 경로는 증명 기록만", P.PATHS == ["results/proof", "results/live"])


def t_private():
    print("■ 5. 개인 금융정보 제외")
    import collect as CO
    tmp = tempfile.mkdtemp()
    p = os.path.join(tmp, "l.jsonl")
    open(p, "w", encoding="utf-8").write(json.dumps({"ts": "t", "mode": "dry", "event": "plan", "capital": 1000000,
                                                     "buying_power": 5, "buys": [["A", 1]]}) + "\n")
    it = CO.toss(p, "B", "toss_fund")
    check("잔고·자금 필드가 장부에 안 들어간다", "capital" not in it[0]["payload"] and "buying_power" not in it[0]["payload"]
          and it[0]["payload"]["buys"] == [["A", 1]])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tmp = tempfile.mkdtemp()
    t_ledger(tmp)
    t_verdict()
    t_controls()
    t_publish()
    t_private()
    bad = [n for n, ok in R if not ok]
    print(f"\n■ 결과 — 통과 {len(R) - len(bad)}건 / 실패 {len(bad)}건")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
