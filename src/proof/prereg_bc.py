# -*- coding: utf-8 -*-
"""트랙 B·C 사전등록 — 결과를 보기 전에 예측·판정 기준·판정 시점을 고정한다.

산출: results/proof/prereg_B.json, prereg_C.json (+ 증명 장부, sha256)
**한 번 쓰면 다시 쓰지 않는다.** 바꾸려면 새 버전(prereg_B_v2.json)을 만들고 이유를 적는다 —
그래야 '결과를 보고 기준을 옮겼다'는 의심이 생기지 않는다.

판정 규칙(공통): 미리 정한 개수의 관측이 모이면 한 번만 판정한다. 그 사이에는 재기만 한다
(매일 보다가 처음 넘는 순간 판정하면 시간축 다중검정이다 — src/live/track.py 와 같은 원칙).
  t = 평균 / (표준편차 / √n), 예측 방향 기준
  t ≥ +1.65 → 재현 / t ≤ −1.65 → 반증 / 그 사이 → 보류(효과가 있어도 이 표본으로는 못 가림)
"""
import os, sys, json, hashlib, datetime as _dt
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ledger as L          # noqa: E402

KST = _dt.timezone(_dt.timedelta(hours=9))


def _stats(x, sign):
    x = pd.Series(x).dropna()
    m, s = float(x.mean()), float(x.std())
    need = (1.65 * s / abs(m)) ** 2 if m != 0 else float("inf")
    return dict(hist_mean=m, hist_sd=s, hist_n=int(len(x)), hist_t=m / s * np.sqrt(len(x)),
                hist_pos_share=float((x > 0).mean()), predicted_sign=sign,
                months_for_t165=round(need, 1))


def build_b():
    h = pd.read_csv(os.path.join(L.DIR, "history_B.csv"))
    claims = []
    spec = [
        ("B1", "ic_BCD", +1, 12, "안정성+성장성+저평가 합산 점수가 다음 달 수익 순위를 맞힌다"),
        ("B2", "ic_LD", +1, 12, "저평가(업종 내) 점수가 맞힌다"),
        ("B3", "ic_LC", +1, 12, "성장성 점수가 맞힌다"),
        ("B4", "ic_LB", +1, 12, "안정성 점수가 맞힌다"),
        ("B5", "ic_LA", -1, 24, "'시장 관심' 점수는 반대로 맞힌다(뜨거운 종목이 덜 오른다)"),
        ("B6", "top50_minus_uni", +1, 36, "BCD 상위 50 동일가중이 유니버스 동일가중을 이긴다"),
    ]
    for cid, col, sign, n_dec, text in spec:
        st = _stats(h[col], sign)
        m, s = st["hist_mean"], st["hist_sd"]
        st.update(id=cid, metric=col, claim=text, decide_at_n=n_dec,
                  expected_mean_pi80_at_decision=[m - 1.28 * s / np.sqrt(n_dec), m + 1.28 * s / np.sqrt(n_dec)],
                  rule="예측 방향 t ≥ 1.65 재현 / ≤ −1.65 반증 / 사이 보류")
        claims.append(st)
    record_only = _stats(h["a_hot_minus_uni"], -1)
    record_only.update(id="B7", metric="a_hot_minus_uni",
                       claim="'시장 관심' 상위 20% 가 유니버스보다 못하다 — 과거 효과가 너무 작아(필요 520개월) 판정하지 않고 기록만")
    return dict(
        track="B", version=1, created_at=_dt.datetime.now(KST).isoformat(timespec="seconds"),
        observation="월말 스냅샷(src/proof/track_b.py) → 다음 달 말 실현 수익. 렌즈 정의·유니버스는 FUNDAMENTAL.md 와 동일",
        history_window=f"{h['ym'].min()} ~ {h['ym'].max()} 구성월 (가격수익, 주식수 결측 수정 후)",
        first_snapshot="2026-09 (2026-10-02 생성 — 기준일 뒤에 만들었으나 결과월(10월) 전이라 source=late 로 표시하고 판정에 포함)",
        interim="6개월째 중간 보고(판정 아님)",
        claims=claims, record_only=[record_only],
        history_file="history_B.csv", history_digest=L.digest(json.loads(h.to_json(orient="records"))))


def build_c():
    h = pd.read_csv(os.path.join(L.DIR, "history_C2.csv"), index_col=0)
    st = _stats(h["net"], -1)
    st.update(id="C2", claim="미국 S&P500 +1% 이상 다음날 KOSPI200 ETF(069500) 시가→종가 추격 매수는 진다",
              unit="거래(회)", decide_at_n=100,
              rule="100회째: 평균 < 0 이면 재현, 평균 > +0.20%(과거 대비 t≈+1.8) 이면 반증, 그 사이 보류. "
                   "효과(−0.10%)가 1회 표준편차(1.1%)에 비해 작아 검정력이 낮다 — 부호 확인 수준임을 미리 적는다",
              cost="왕복 수수료 0.03%, ETF 거래세 없음, 시가 = 네이버(KRX 시가), 종가 = Yahoo(KRX 종가)")
    return dict(
        track="C", version=1, created_at=_dt.datetime.now(KST).isoformat(timespec="seconds"),
        controls=[
            dict(id="C1", claim="장중 복합신호 상위 3종목(장중 +3% 노림)은 진다",
                 note="src/live/track.py 가 이미 사전등록·기록 중 — results/live/track_frozen.json, 판정 21/60/120거래일"),
            st],
        history_file="history_C2.csv", history_digest=L.digest(json.loads(h.reset_index().to_json(orient="records"))))


def write(obj, name):
    path = os.path.join(L.DIR, name)
    if os.path.exists(path):
        print(f"{name} 이미 있음 — 사전등록은 다시 쓰지 않는다")
        return None
    body = json.dumps(obj, ensure_ascii=False, indent=1, default=float)
    # Windows 텍스트 모드는 LF 를 CRLF 로 바꿔 쓴다 → 파일 바이트가 sha256 계산 대상과 달라진다
    # (2026-10-02 실제로 어긋나 발견). 해시를 건 파일은 항상 LF 로 쓴다.
    open(path, "w", encoding="utf-8", newline="\n").write(body)
    sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    open(path + ".sha256", "w").write(sha + "\n")
    L.append([dict(track=obj["track"], system="research", kind="prereg", key=f"{obj['track']}:research:prereg:v{obj['version']}",
                   mode="prereg", source="prereg", payload=dict(file=name, sha256=sha, content=json.loads(body)))])
    print(f"{name} 고정 — sha256 {sha[:16]}…")
    return sha


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    write(build_b(), "prereg_B.json")
    write(build_c(), "prereg_C.json")
