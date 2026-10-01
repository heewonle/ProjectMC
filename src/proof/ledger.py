# -*- coding: utf-8 -*-
"""증명 장부 — 모든 트랙의 기록을 한 파일에 '이어 쓰기만' 한다 (RESEARCH_PLAN.md 공통 기반 2).

results/proof/ledger.jsonl, 한 줄 = 한 레코드
  seq      일련번호
  ts       장부에 들어간 시각(KST)
  track    A(코어-위성) / B(재무+지수) / C(대조군)
  system   live(수동 전진검증) / toss_core / toss_fund / research
  kind     prereg / select / settle / order / fill / track / note …
  key      같은 사건을 가리키는 고유 이름 (예: A:live:settle:20260923)
  mode     paper / small / live / dry
  source   realtime / late / stale / reconstructed / research
  payload  원본 기록(요약 또는 전문)
  digest   payload 의 해시 — 같은 key 의 내용이 바뀌었는지 판단
  revises  내용이 바뀌어 다시 넣은 경우 이전 레코드의 hash (정정 이력)
  prev     직전 레코드의 hash  ┐ 해시 사슬: 중간 레코드를 고치면
  hash     이 레코드의 hash    ┘ verify() 가 그 지점을 찾아낸다

원칙
  · 덮어쓰지 않는다. 같은 key 가 같은 내용이면 건너뛰고, 다르면 '정정' 레코드를 새로 붙인다.
  · mode·source 를 레코드에 박는다. 폴더로 구분하면 옮기는 순간 섞인다(projectmc-forward-test).
"""
import os, sys, json, hashlib, datetime as _dt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIR = os.environ.get("PROJECTMC_PROOF_DIR") or os.path.join(ROOT, "results", "proof")
PATH = os.path.join(DIR, "ledger.jsonl")
KST = _dt.timezone(_dt.timedelta(hours=9))
GENESIS = "0" * 64


def _canon(o):
    return json.dumps(o, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def digest(payload):
    return hashlib.sha256(_canon(payload).encode("utf-8")).hexdigest()


def read(path=None):
    path = path or PATH
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _record_hash(r):
    body = {k: v for k, v in r.items() if k != "hash"}
    return hashlib.sha256(_canon(body).encode("utf-8")).hexdigest()


def verify(path=None):
    """해시 사슬 검사. (정상 여부, 처음 깨진 seq 또는 None, 레코드 수)."""
    recs = read(path)
    prev = GENESIS
    for r in recs:
        if r.get("prev") != prev or _record_hash(r) != r.get("hash"):
            return False, r.get("seq"), len(recs)
        prev = r["hash"]
    return True, None, len(recs)


def append(items, path=None):
    """items: dict(track, system, kind, key, mode, source, payload) 목록.
    같은 key·같은 digest 는 건너뛰고, 같은 key·다른 digest 는 정정으로 붙인다. 붙인 수를 돌려준다."""
    path = path or PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, bad, _ = verify(path)
    if not ok:
        raise RuntimeError(f"증명 장부 해시 사슬이 seq {bad} 에서 깨졌다 — 이어 쓰지 않는다: {path}")
    recs = read(path)
    latest = {}
    for r in recs:
        latest[r["key"]] = r
    prev = recs[-1]["hash"] if recs else GENESIS
    seq = recs[-1]["seq"] if recs else 0
    added = 0
    with open(path, "a", encoding="utf-8") as f:
        for it in items:
            dg = digest(it["payload"])
            old = latest.get(it["key"])
            if old is not None and old["digest"] == dg:
                continue
            seq += 1
            r = dict(seq=seq, ts=_dt.datetime.now(KST).isoformat(timespec="seconds"),
                     track=it["track"], system=it["system"], kind=it["kind"], key=it["key"],
                     mode=it.get("mode"), source=it.get("source"), payload=it["payload"],
                     digest=dg, revises=old["hash"] if old is not None else None, prev=prev)
            r["hash"] = _record_hash(r)
            f.write(_canon(r) + "\n")
            prev = r["hash"]
            latest[it["key"]] = r
            added += 1
    return added
