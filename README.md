# ProjectMC — 단타 매매기법 효용성 검증

KOSPI/KOSDAQ 가격 데이터로 단타 기법 **25종**을 검정했다. 주 구간 2024~2026년,
장기 검정 2015~2026년(12개년), 대조 시장은 미국 전 종목(5,073개).
상장폐지 종목을 편입해 생존편향을 보정했고, 거래비용은 호가단위·시장충격·미체결까지 실측했다.

> **실전 체결 제약까지 반영하면 살아남는 기법이 없다.** 예외는 하나뿐이고,
> 그 하나도 왜 되는지 인과까지 규명했다. 그 과정에서 가설 8개를 기각했고, **지우지 않고 남겼다.**

> ⚠️ 과거 데이터 기반 통계 분석이며 **투자 권유가 아니다.**

## 어디서부터 보면 되나

문서가 16개다. 전부 읽을 필요는 없다.

| 시간 | 보는 곳 |
|---|---|
| **3분** | 바로 아래 **「결론 네 줄」** |
| **15분** | [OVERVIEW.md](OVERVIEW.md) — 연구 전체를 결론만 모아 정리 |
| **1시간** | [REPORT.md](REPORT.md) §4.11~4.18 — 유일하게 살아남은 규칙과 그 **인과** |
| **코드를 볼 때** | 아래 **「엔지니어링으로 봐 주셨으면 하는 것」** |
| **직접 돌릴 때** | 아래 **「실행 순서」** — 데이터는 전부 재생성된다 |

### 결론 네 줄

```
1  장중 기법은 구조적으로 진다      장중 기대수익이 12개년 중 12개년 음수
2  매일 하는 오버나이트도 진다      수익의 56.8%가 '매수 불가능한 상한가 종목'에서 나온다
3  살아남은 것은 하나뿐             휴장이 긴 날 종가 매수 → 재개일 시가 매도. 12개년 전부 양수, 연 19.9%
4  그런데 '금요일 효과'는 없다      휴장일수를 통제하면 요일 효과가 사라진다. 요일은 진짜 변수가 아니었다
```

3번은 전진분석(9/9 표본외 흑자), 파라미터 격자(20개 조합 전부 유의), 미국 시장 재현(+0.35%p)을 통과했다.
4번은 **내가 처음 세운 가설이 틀렸다는 결론**이다. 그 경로를 [REPORT.md](REPORT.md) §4.15·4.17·4.18에 남겼다.

## 엔지니어링으로 봐 주셨으면 하는 것

분석 결과보다 **결과를 믿을 수 있게 만든 장치** 쪽을 봐 주시면 좋겠다.

| 무엇 | 어디 | 왜 만들었나 |
|---|---|---|
| **문서 ↔ 결과 자동 대조** | [`src/verify_report.py`](src/verify_report.py) | 보고서가 인용한 수치 **143건**을 `results/*.csv`와 대조한다. 분석을 고친 뒤 문서의 숫자만 낡는 일을 막는다 |
| **무인 운영** | [`src/live/`](src/live/README.md) | 결론을 실거래로 확인한다. 2026-09부터 OS 스케줄러로 가동 중 (바로 아래 **운영** 절) |
| **생존 편향 보정** | [`src/fetch_delisted.py`](src/fetch_delisted.py) | 상폐 84종목을 되살려 편입. **2015~2023 구간은 미보정**이라고 문서에 적어 두었다 |
| **체결 마찰 실측** | [`src/frictions.py`](src/frictions.py) | 호가단위·시장충격·미체결을 가정이 아니라 실측값으로 |
| **기각된 가설 8개** | [REPORT.md](REPORT.md) | 스필오버·지수수준·개인비중·수요누적·리스크프리미엄·달력시간 모멘텀·가격제한폭·주목도. **지우지 않았다** |

## 문서 지도 — 16개가 한 갈래로 이어진다

연구가 갈라져 나온 순서대로다. **코드와 문서는 전부 `main`에 있다** (브랜치 표기는 작업했던 위치일 뿐이다).

```
REPORT.md              본 연구 — 일봉·60분봉 기법 25종              src/run_*.py
  │                    OVERVIEW.md = 전체 결론 모음 · RESEARCH_PLAN.md = 계획
  │
  ├─ SCALPING.md             분 단위로 내려간 확장 검정 (일반 13종)   src/scalp_*.py
  │   ├─ SCALPING_YOUTUBE.md   유튜브에서 도는 기법 8종
  │   ├─ SCALPING_COMBO.md     기법 보완·조합
  │   ├─ SCALPING_ARENA.md     어떤 방식이 가장 적합한가 — 설계·검증  src/arena/
  │   ├─ SCALPING_ARENA2.md    보완점과 새 기법                      src/arena2/
  │   ├─ SCALPING_PORTFOLIO.md 포트폴리오 구성과 리스크 관리          src/portfolio/
  │   └─ SCALPING_OPERATIONS.md 운용 원칙과 개선점
  │
  └─ AUTOTRADE.md          자동매매 — 코어-위성 × 토스증권 Open API  src/autotrade/
      └─ FUNDAMENTAL.md      재무제표 기반 종목 선별                 src/fundamental/
          └─ TREND_HOLDING.md  추세 수명과 지수를 이기는 보유기간     src/holding/
              └─ MIX.md          지수 ETF와 섞는 비율 (권장 지수 60%) src/mix/
                  └─ RECHECK_SHARES.md  주식수 결측 수정 후 재확인 — 결론 모두 유지
```

`▸` **RECHECK_SHARES.md를 먼저 보셔도 좋다.** 데이터 결측을 하나 고친 뒤
  **앞선 연구 세 건을 전부 다시 돌려** 결론이 바뀌는지 확인한 기록이다.

## 운영 — 사람이 매일 켜지 않아도 도는 부분

백테스트로 끝내지 않고, 결론을 실거래로 확인하는 전진검증을 **무인으로 돌리고 있다** (`src/live/`).
OS 작업 스케줄러가 평일 정해진 시각에 `auto.py`를 부르고, 할 일이 없으면 조용히 끝난다.

```
평일 17:10   auto.py refresh    일봉 증분 갱신 + 자체검정
평일 15:10   auto.py pick       매매일이면 종목 선정
평일 15:25   auto.py guard      선정이 실제로 됐는지 감시
평일 09:15   auto.py settle     미정산 기록 정산
평일 18:00   auto.py track      전진 추적 + 알림
```

**매매일인지, 정산 대상인지를 스크립트가 스스로 판정한다.** 그래서 평일마다 같은 시각에
돌려도 되고, 아무 날에나 돌려도 안전하다. 모든 실행은 `results/live/auto.log`에 남고,
증명 기록은 주 1회 자동 커밋된다.

### 운영에서 지키기로 한 것

| 규칙 | 이유 |
|---|---|
| **주문은 사람이 낸다.** 자동 주문은 하지 않는다 | 체결가 기록이 T1(체결 충실도)의 유일한 입력이라 정확해야 한다 |
| 실패해도 예외를 밖으로 던지지 않는다 | 스케줄러가 오류 창을 띄우면 **다음 실행이 막힌다** |
| 휴장일 표에 연도가 없으면 **조용히 추측하지 않고 예외** | 휴장일수를 잘못 세면 전략의 발동일 자체가 틀어진다 |
| 실전/모의는 `results/live/live_dates.txt`에 적힌 날로만 가른다 | 기본값이 모의다. 실전은 명시해야만 된다 |

### 운영에서 실제로 터진 것

> **종가가 1,940종목 어긋나 있었다.** 원본 수집이 15:24에 이뤄진 날이 있었는데,
> 한국 종가는 15:20~15:30 동시호가에서 정해진다. 그 전에 받으면 미완성 값이 들어온다.
> 에러는 나지 않았다 — 값만 틀려 있었다.
>
> 조치: 일봉 갱신을 **16시 이후로** 못박고, 갱신 직후 자체검정(`selftest.py`)이
> 이상을 잡도록 했다. 수집 시각 자체가 데이터 정확성의 입력이라는 걸 이때 배웠다.

## 실행 순서

```bash
python src/fetch_universe.py    # KOSPI/KOSDAQ 보통주 목록 (네이버)
python src/fetch_daily.py       # 전 종목 일봉 2023-06 ~ 2026-09  (~3분)
python src/fetch_delisted.py    # 상장폐지 84종목 일봉 (생존편향 보정)
python src/clean.py             # 상폐 편입 + 거래정지일/OHLC 모순 행 제거
python src/screen.py            # 일별 매매 후보 유니버스 생성
python src/fetch_hourly.py      # 후보 종목 60분봉 (Yahoo)      (~3분, 106MB)
python src/hourly_prep.py       # 장중 테이블 + 일봉 대조 QA

python src/run_all.py           # 일봉 기법: 엣지 측정 + 10만원 시뮬레이션
python src/run_hourly.py        # 60분봉 기법 + 시간대별 수익 분해
python src/sensitivity.py       # 슬리피지 민감도 + 연도별 분해
python src/benchmarks.py        # KOSPI/KOSDAQ/개별주 buy&hold
python src/answer_table.py RVOL급증        # 핵심 답 표
python src/answer_table.py 거래대금상위    # 대조군
```

후속 검정 (2차 개정):

```bash
python src/fetch_multires.py    # 5/15/30분봉 (최근 60일 한정)
python src/run_multires.py      # 봉 해상도 민감도 — ORB가 5분봉에서도 지는가
python src/fetch_history.py     # 장기 일봉 2015~2026 (~5분, 612만 행)
python src/run_regime.py        # 레짐 의존성 — 12개년 수익 구조
python src/frictions.py         # 체결 마찰 실측 (호가단위·시장충격·미체결)
python src/run_frictions.py     # 실측 마찰 적용 재계산
python src/run_overnight.py     # 오버나이트 12년 검정 (체결 제약 포함)
python src/run_overnight_decomp.py   # 프리미엄 원인 분해

python src/run_friday.py        # 금요일 효과 — 가설 판별 (경과시간/선정/꼬리/상쇄)
python src/run_friday_intraday.py    # 룩어헤드 결정적 검정 (15:00까지 정보만)
python src/run_friday_final.py  # 최종 검정 — 위약·표본외·연도별·10만원
python src/run_walkforward.py   # 전진분석 — 요일 선택까지 매년 재적합
python src/run_friday_grid.py   # 파라미터 격자 + 실행 시점(15:00 vs 종가)
python src/fetch_us.py          # 미국 전 종목 일봉 (~3분, 221MB)
python src/run_crossmarket.py   # 타 시장 재현 — 한국 vs 미국
python src/run_causal.py        # 인과 규명 — 스필오버/지수/개인비중/시간/추세
python src/run_closure.py       # 일반화 — 요일이 아니라 휴장 길이
python src/run_puzzle.py        # 수수께끼 — RVOL 상호작용의 정체
python src/run_attention.py     # 주목도 가설 검정 (신선도·의외성·감쇠)
python src/figures.py           # results/figs/*.png (14종)
python src/run_indicators.py  기술적 지표·단기 이상현상 15종 (미국 검증과 동일 15종)
  verify_report.py     # 보고서 수치 ↔ CSV 자동 대조
```

> **주의:** `run_friday_final.panel()`에 시장 거래일 달력 필터가 내장되어 있다(§3 함정 6).
> 이 필터를 빼면 '휴장이 긴 날' 전략의 연환산이 +19.9% → +92.9%로 부풀려진다.

네트워크가 필요한 단계는 `fetch_*`, `benchmarks`, `figures`뿐이다. 이후 단계는 로컬 데이터로 재실행된다.

**상장폐지 목록만 예외다.** `data/external/delisted_codes.csv`는 KRX KIND에서 브라우저로 1회 수집한 것이다(KIND는 JS 기반 anti-bot이라 requests로는 표 내용이 오지 않는다). 기간을 넓히려면 KIND의 `delcompany.do?method=searchDelCompanySub` 페이지를 브라우저로 열어 표를 다시 추출해야 한다. KIND 내부 companyId에 `0`을 붙이면 6자리 종목코드가 된다.

## 모듈

| 파일 | 역할 |
|---|---|
| `common.py` | HTTP 세션·재시도·경로 |
| `clean.py` | 상폐 종목 편입 + **거래정지일 제거** — 이 단계를 건너뛰면 RVOL이 발산해 결과가 무의미해진다 |
| `screen.py` | D-1 정보만으로 매매일 D의 후보 확정 (룩어헤드 차단) |
| `engine.py` | 10만원 현실 시뮬레이터 (정수 주, 수수료·거래세·슬리피지) |
| `engine_ratio.py` | 비율 기반 시뮬레이터 (자본제약 제거 → 기법 순수 엣지) |
| `strategies_daily.py` | 일봉 기법 19종 신호 |
| `hourly_strategies.py` | 60분봉 기법 6종 + **가격 스케일 정합화** + VWAP 룩어헤드 차단 |
| `answer_table.py` | "10만원 → 1년 뒤" 표 생성 |
| `fetch_delisted.py` | 상폐 종목 일봉 — 네이버는 상폐 후에도 과거 일봉을 준다 |
| `run_multires.py` | 5/15/30/60분봉 ORB 비교 (레인지 길이 효과 / 탐지 정밀도 효과 분리) |
| `run_regime.py` | 2015~2026 연도별 오버나이트·장중 분해 |
| `run_overnight.py` | 종가베팅 12년 검정 — **상한가 미체결 제약 포함** |
| `frictions.py` | KRX 호가가격단위·가격제한폭. 슬리피지를 가정이 아닌 실측으로 |
| `run_frictions.py` | 체결 방식별 마찰 — 동시호가는 스프레드 0, 대신 미체결 위험 |
| `run_overnight_decomp.py` | 오버나이트 프리미엄을 요인별로 분해 |
| `run_friday.py` | 금요일 효과 가설 판별 — 경과시간 / 선정편향 / 꼬리 / 상쇄 |
| `run_friday_intraday.py` | **룩어헤드 결정적 검정** — 60분봉으로 15:00까지 정보만 써서 재현 |
| `run_friday_final.py` | 최종 검정 + 10만원 시뮬레이션 |
| `run_friday_robust.py` | 반증 시도 모음 (R1은 전략 자체를 바꿔버린 실패한 검정 — 기록용) |
| `run_walkforward.py` | **전진분석** — 요일 선택까지 매년 재적합. 9/9 표본외 흑자 |
| `run_friday_grid.py` | 파라미터 격자 + **실행 시점** — 종가 동시호가 체결이 필수임을 보임 |
| `fetch_us.py` | 미국 보통주 목록(NASDAQ Trader) + Yahoo 일봉 |
| `run_crossmarket.py` | 한국 vs 미국 요일 패턴 비교 |
| `run_causal.py` | **인과 규명** — 글로벌 스필오버·지수·개인비중·휴장시간·소멸추세 검정 |
| `run_closure.py` | 일반화된 규칙 + **시장 달력 교차검증**(종목별 미거래일 오인 제거) |
| `run_puzzle.py` | 수요누적·리스크프리미엄·모멘텀·가격제한폭 가설 검정 |
| `verify_report.py` | **REPORT.md 인용 수치 ↔ results/*.csv 자동 대조** (143건) |
| `run_attention.py` | 주목도 가설 검정 — '의외성' 예측이 반대로 나옴 |

## 산출물

```
data/raw/daily/daily.parquet          일봉 원본 (195만 행)
data/raw/daily/delisted_daily.parquet 상폐 84종목 (47,267 행)
data/raw/daily/daily_long.parquet     장기 일봉 2015~2026 (612만 행)
data/raw/daily/us_daily.parquet       미국 전 종목 2015~2026 (1,144만 행)
data/raw/hourly/hourly.parquet        60분봉 (883만 행)
data/raw/hourly/bars_{5,15,30}m.parquet  분봉 (최근 60일)
data/external/delisted_codes.csv      KIND 상폐 목록 (브라우저 수집)
data/interim/daily_clean.parquet      정제·통합 일봉
data/interim/candidates.parquet       일별 매매 후보
results/answer_*.csv                  핵심 답 표
results/ratio_results.csv             기법별 엣지 (비용 전/후)
results/cash_results.csv              10만원 시뮬레이션
results/hourly_results.csv            장중 기법
results/multires_*.csv                봉 해상도 민감도
results/regime.csv                    12개년 수익 구조
results/overnight_longrun.csv         오버나이트 12년 검정 (체결가능/미체결무시)
results/frictions_*.csv               실측 마찰 적용 결과
results/decomp_*.csv                  프리미엄 요인 분해
results/friday_*.csv                  금요일 효과 (위약검정·연도별·자산곡선·격자)
results/walkforward_*.csv             전진분석 (선택내역·연도별·격자)
results/crossmarket_*.csv             한국 vs 미국 재현
results/causal_*.csv                  인과 검정 (스필오버·지수·개인비중·추세)
results/closure_*.csv                 휴장일수 일반화 전략
results/puzzle_*.csv                  수수께끼 검정 (RVOL·거래량·반전·방향·한미비교)
results/attention_*.csv               주목도 검정 (신선도·의외성·2차원)
results/sensitivity_slippage.csv      슬리피지 민감도
results/puzzle_rvol_fillable.csv      RVOL별 비례도 (상한가 제외 — 보고서 §6.2(2))
results/figs/*.png                    그림 14종
```

## 전략 전진 추적 — 기준을 먼저 못 박고, 넘으면 알린다

두 기법을 매일 기록하고, **사전등록된 기준**을 넘으면 알린다.
기준은 `src/live/track.py` 의 `CRITERIA` 에 있다.

**기준을 나중에 정하면 그건 다중검정이다.** 쌓인 데이터를 보고 "이 정도면
되겠다"고 하는 순간 §4 내내 피해온 함정에 빠진다. 그래서 먼저 적어 둔다.

| 전략 | 상태 | 백테스트 | 알림 조건 |
|---|---|---|---|
| 휴장 프리미엄 | 실전 검증 중 | 회당 +0.34%, t=5.93 | T1·T2·T3 **전부** 통과 |
| **KOSPI 매수보유** | **기준선** | 연 +11.4%, 샤프 +0.56 | 게이트 없음 (항상 살 수 있다) |
| 장중 복합신호 +3% | **기각됨** | 상위3 -0.457% (t=-2.66) | 판정시점 도달 & 평균>0 & **t≥2.86** |

### 1개월로 무엇을 알 수 있는가 — 둘의 답이 다르다

| 시점 | 알 수 있는 것 |
|---|---|
| **5회차 (10/2 시작 시 10/30, 약 4주)** | **휴장 프리미엄 T1·T2** |
| 9회차 (약 12월 중순) | 휴장 프리미엄 T3 |

**휴장 프리미엄은 1개월이면 충분하다.** T1(체결 충실도)·T2(선정 재현성)는
수익률이 아니라 **체결가 이탈과 순위 중첩**을 재기 때문에 분산이 작다.
표적을 T1~T3 로 바꾼 이유가 이것이다(§9.1).

**장중 전략은 1개월로 수익률을 판정할 수 없다.** 일별 표준편차가 **1.65%** 다.

| 기간 | 거래일 | t≥2.86 을 넘기려면 필요한 일별 평균 | 연환산 |
|---|---:|---:|---:|
| **1개월** | 21 | **+1.031%** | +1,225% |
| 3개월 | 60 | +0.610% | +363% |
| 6개월 | 120 | +0.431% | +196% |

1개월 문턱 +1.03% 는 휴장 프리미엄(+0.34%)의 **3배**다. 그런 전략은 없다.
문턱을 t≥2.0 으로 낮춰도 +0.72% 가 필요하다 — 여전히 불가능하다.
**1개월 수치는 참고용이고 판정이 아니다.** 원장에는 계속 쌓인다.

### 지수를 같이 추적하는 이유

KOSPI 매수보유는 **아무것도 안 했을 때의 성과**다. §5.8 에서 팩터 12종과
지수 전술 13종이 전부 여기에 졌다. 그러니 **휴장 프리미엄이 이걸 못 이기면
굳이 매매할 이유가 없다.**

비교는 **계좌 관점**으로 한다. 휴장 프리미엄은 22% 의 날만 시장에 있으므로
매매일 수익률끼리 비교하면 노출이 낮은 쪽이 부당하게 좋아 보인다. 그래서
매매일에만 수익을 넣고 나머지 날은 0 으로 채운 **잔고 곡선**끼리 비교한다.

**모의 기록을 실현 수익으로 세지 않는다.** `settle_*.json` 의 `model_mean`
(모델 예측)과 `real_mean`(실제 체결가 기준)은 다른 값이다. 실현값이 없으면
결측으로 두고, 비교 자체를 거부한다 — 모델값으로 메우면 성과를 지어내는
것이 된다. 자가검정 §14 가 이걸 지킨다.

### 판정 시점을 미리 정한다

매일 평가하면서 '처음 넘는 순간' 알리면 **시간축 다중검정**이다.
21일간 매일 재면 우연히 넘는 날이 생긴다. 그래서 표본이
`MILESTONES = [21, 60, 120]` 에 **도달했을 때만** 판정한다.
그 사이에는 재기만 하고 판정하지 않는다.

장중 전략은 이미 기각됐는데 왜 계속 추적하는가. 둘이다.

- 기각이 표본외에서도 유지되는지 보는 것이 **사전등록된 검정**이다
- 되살아나면 그건 진짜 발견이다 — 단 문턱이 높아야 한다

t 문턱 2.86 은 `sqrt(2·ln 60)` 이다. §4 에서 60여 변형을 뒤졌으므로
그만큼의 다중검정 보정이 필요하다. **사망 기준(t ≤ -2.86)도 같이 뒀다** —
확정적으로 죽으면 추적을 끝낸다.

### 계수를 얼린다

전진 회귀를 매일 재적합하면 '계속 고치는 모델'이라 무엇을 검정하는지
흐려진다. `track.py freeze` 로 한 번 적합해 계수를 해시와 함께 저장하고,
그 뒤로는 **고정된 계수로만** 평가한다. 휴장 프리미엄의 사전등록과 같다.

현재 동결: 478,326행 / ~2026-09-21 / 신호 16종 / `hash 3d73b0c649fc9c1f`
**표본외는 동결일 이후만 센다.**

```bash
python src/live/track.py freeze     # 한 번만
python src/live/track.py daily      # 적재 + 대조 (18:00 자동)
python src/live/track.py evaluate   # 대조만
```

### 알림이 오면

`results/live/ALERT.md` 가 생기고, Windows 알림이 뜨고, `status` 맨 위에
크게 표시된다. 조건이 풀리면 알림도 **거둬간다**.

알림은 "사전등록한 수치 기준을 넘었다"는 뜻이지 **투자 권유가 아니다.**
자금을 넣을지는 사람이 정한다.

검정해 둔 것(자가검정 §13): 부활 조건에 울린다 / 사망 조건에 울린다 /
애매하면(t=+0.25) **안 울린다** / 60일 미만이면 안 울린다 / 조건이 풀리면
거둬간다.

## 결과 확인 — 언제든

`check.bat` 를 더블클릭하면 된다. 세 가지가 차례로 나오고 창이 멈춘다(`pause`).

1. **상태 · 건강 · 사람이 할 일** (`auto.py status`)
2. **T1~T3 전진검증 리포트** (`report.py`)
3. **전략 추적** (`track.py evaluate`) — 휴장 프리미엄 / KOSPI 기준선 /
   장중 복합신호, 그리고 '언제 무엇을 알 수 있는가'

또는 명령으로:
```bash
python src/live/auto.py status     # 상태 + 건강 + 사람이 할 일
python src/live/report.py          # T1~T3 상세
python src/live/track.py evaluate  # 전략 추적 + 지수 대비
```

`status` 가 세 가지를 한 번에 보여준다.

1. **상태** — 다음 매매일, 실전 지정일, 선정·정산 기록
2. **건강 상태** — `guard` 와 **같은 검사**를 돌려 문제를 표시한다.
   (`guard` 는 스케줄러용이라 종료코드로만 알린다. 사람이 볼 때는 여기서
   본다. 검사 함수는 `guard_check()` 한 벌이라 둘이 어긋나지 않는다.)
3. **사람이 해야 할 일** — 자동으로 안 되는 부분을 짚어준다.

### 자동이 아닌 것 — 주문과 체결가 기록

**주문은 사람이 낸다.** 실전일 15:10 에 선정이 끝나고 주문지
(`results/live/select_<날짜>.csv`)가 나오지만, 실제 매수는 증권사에서
직접 해야 한다. 자동 주문은 **의도적으로** 넣지 않았다.

**체결가 기록도 사람이 한다.** 매매 후 `results/live/fills_<날짜>.csv` 에
실제 체결가를 적어야 **T1(체결 충실도)** 이 계산된다. T1 은 이 전진검증의
주 목표이고, 그 유일한 입력이 사람이 적는 이 숫자다. 백테스트가 가정한
'종가 = 체결가'가 맞는지를 여기서만 확인할 수 있다.

`status` 가 이 둘을 '사람이 해야 할 일'에 띄워 준다.

## 무인 실행 (Windows 작업 스케줄러)

등록된 작업 다섯 개. 전부 평일(월~금)이고 `lhw45` 계정 대화형 실행이다.

| 작업 | 시각 | 호출 | 하는 일 |
|---|---|---|---|
| `ProjectMC-Settle` | **09:15, 10:30, 16:30** | `run_auto.bat settle` | 전 매매일 기록 정산 |
| `ProjectMC-News-AM` | 10:00 | `run_news.bat` | 뉴스 수집 — **그 시각에 보였다는 증거** |
| `ProjectMC-Pick` | **15:10, 15:15** | `run_auto.bat pick` | 매매일이면 종목 선정 |
| `ProjectMC-Guard` | **15:25** | `run_auto.bat guard` | **선정·정산 감시. 실패면 exit 1** |
| `ProjectMC-News-PM` | 15:40 | `run_news.bat` | 뉴스 수집 — 당일 전체 |
| `ProjectMC-Refresh` | 17:10 | `run_auto.bat refresh` | 일봉 갱신 + 자가검정 70건 |
| `ProjectMC-Track` | **18:00** | `run_auto.bat track` | **시간봉 갱신 + 전략 추적 + 알림** |

**어떤 작업도 주문을 내지 않는다.** 주문과 체결 기록은 사람이 한다(§9.1).

### 정산은 세 번 시도한다

정산은 재개일 **시가**로 매도가를 계산한다. 가격은 네이버에서 실시간으로
받아오는데, Settle 은 09:15 에 돌고 장은 09:00 에 열리니 **15분 여유뿐**이다.
봉이 아직 안 올라오면 `sell_open` 이 결측이 된다.

그 상태로 `settle_*.json` 을 쓰면 `cmd_settle` 이 '이미 정산됨'으로 보고
**다시는 시도하지 않는다.** 깨진 기록이 영구히 남는다. 그래서 두 겹으로 막았다.

1. `settle.py` 가 **결측이면 파일을 쓰지 않고 종료코드 2로 끝낸다**
2. 트리거를 **09:15 / 10:30 / 16:30** 세 번으로 늘렸다
   (이미 정산된 건 건너뛰므로 여러 번 돌아도 안전하다)

2026-09-28 03:58 에 실제로 확인했다 — 장 시작 전에는 네이버가 당일 봉을
주지 않는다. 이 가드가 없었다면 그날 09:15 에 NaN 정산이 기록되고
재시도가 막혔을 것이다. 자가검정 §15 가 이걸 지킨다.

`Guard`(15:25)는 두 번의 시도가 모두 실패한 뒤에야 경고하므로 오경보가 없다.

### 선정은 두 번 쏘고, 한 번 더 확인한다

동시호가는 15:20 에 시작한다. 그 전에 선정이 끝나야 표본이 된다.
그래서 15:10 과 **15:15** 두 번 건다. `cmd_pick` 은 그날 이미 `realtime`
기록이 있으면 건너뛰므로, 15:10 이 성공하면 15:15 는 조용히 지나간다.
15:10 이 실패했을 때만 15:15 가 받아낸다.

15:25 의 `guard` 는 **사후 확인**이다. 셋 중 하나라도 걸리면 **0이 아닌
코드로 끝내** 스케줄러 기록에 빨간 줄을 남긴다.

1. 매매일인데 `realtime` 선정 기록이 없다
2. 다가오는 실전일의 사전등록이 빠졌다
3. **재개일이 지났는데 정산이 안 됐다**

3번 덕분에 '정산이 잘 돌았는지'를 사람이 기억해서 볼 필요가 없다.
`Settle`(09:15)이 실패하면 같은 날 `Guard`(15:25)가 잡는다.

왜 필요한가. **2026-09-23(휴장 5일)에 실제로 당했다.** 스케줄러를 그날
16:06 에 등록해 15:10 트리거가 애초에 없었고, 선정은 16:05 에 수동으로 돌아
`late` 로 기록됐다. 표본 하나를 잃었는데 아무것도 경고하지 않았다.
`auto.py` 는 예외를 밖으로 안 던지도록 설계돼 있어(스케줄러 오류창이 뜨면
다음 실행이 막힌다) 조용한 실패가 더 잘 숨는다. `guard` 가 그 구멍을 막는다.

### 전원 설정 — 노트북에서 반드시 확인할 것

처음 등록했을 때 `DisallowStartIfOnBatteries` 가 **True** 였다. 이대로면
**15:10 에 배터리로 돌고 있으면 선정이 통째로 건너뛰어진다.** 실전일에
이러면 매매가 없다. 세 가지를 전부 고쳐 뒀다.

| 설정 | 값 | 이유 |
|---|---|---|
| `DisallowStartIfOnBatteries` | `False` | 배터리여도 실행 |
| `StartWhenAvailable` | `True` | 시각을 놓쳐도 깨어나면 실행 |
| `WakeToRun` | `True` | PC 를 깨워서 실행 |

확인:
```powershell
Get-ScheduledTask | ? { $_.TaskName -like "ProjectMC-*" } | % {
  [PSCustomObject]@{ Task=$_.TaskName
    배터리중지=$_.Settings.DisallowStartIfOnBatteries
    지나도실행=$_.Settings.StartWhenAvailable
    PC깨움=$_.Settings.WakeToRun } } | Format-Table -AutoSize
```

### PC 를 켜두면 자동으로 도는가 — 조건부로 그렇다

2026-09-23 전수 점검 결과.

| 조건 | 도는가 | 근거 |
|---|---|---|
| PC 켜짐 + 로그인 유지 | **예** | 아래 전부 확인 |
| PC 켜짐 + **화면 잠금** | **예** | 잠금은 로그온 상태다 |
| PC 켜짐 + **로그아웃** | **아니오** | `LogonType=Interactive` |
| 절전 (전원 연결) | 해당 없음 | AC 대기모드 진입이 `0x0` = 안 함 |
| 절전 (배터리) | **예** | 깨우기 타이머 사용 + `WakeToRun` |
| PC 꺼짐 | 켠 뒤 실행 | `StartWhenAvailable` |

**유일한 제약은 로그아웃이다.** `LogonType=S4U`(로그온 여부 무관)로 바꾸려
했으나 관리자 권한이 필요해 거부됐다(`Access is denied`). 관리자
PowerShell 에서 아래를 돌리면 이 제약이 사라진다.

```powershell
$pr = New-ScheduledTaskPrincipal -UserId "lhw45" -LogonType S4U -RunLevel Limited
"ProjectMC-Settle","ProjectMC-Pick","ProjectMC-Guard","ProjectMC-Refresh",
"ProjectMC-News-AM","ProjectMC-News-PM" | % {
  Set-ScheduledTask -TaskName $_ -Principal $pr }
```

그 전까지는 **로그아웃하지 말 것**(잠금은 괜찮다).

점검한 것: 작업 스케줄러 서비스 `Running/Automatic`, 깨우기 타이머
AC·DC 모두 `사용`, 여섯 작업 전원 설정, 그리고 `Settle`·`Refresh`·`Guard`·
`News-PM` 을 스케줄러로 실제 실행해 종료코드 확인. `Pick` 은 그날 기록을
덮어쓰지 않도록 `PROJECTMC_LIVE_DIR` 샌드박스로 전 경로를 돌렸다.

확인·재등록:
```powershell
Get-ScheduledTask | Where-Object { $_.TaskName -like "ProjectMC-*" } |
  ForEach-Object { $t=$_; $_.Triggers | ForEach-Object {
    "{0,-22} {1} state={2}" -f $t.TaskName, $_.StartBoundary.Substring(11,5), $t.State } }
```

로그: `results/live/auto.log`, `results/live/news.log` (둘 다 UTF-8).
PowerShell `Get-Content` 로 보면 깨진다 — cp949 로 읽기 때문이다.
`python -c "import io;print(io.open('results/live/news.log',encoding='utf-8').read())"`.

### .bat 은 ASCII 로만 쓸 것

cmd.exe 는 `.bat` 을 **시스템 ANSI 코드페이지(여기서는 cp949)** 로 읽는다.
UTF-8 로 저장한 한글 주석은 바이트 정렬을 밀어 **뒤쪽 줄까지 깨뜨린다.**
실제로 겪은 증상:

```
'THONIOENCODING' is not recognized as an internal or external command
```

`set PYTHONIOENCODING=utf-8` 에서 앞 두 글자가 먹혔다. 앞선 `rem` 줄의
한글이 원인이다. 주석 한 줄이 실행 줄을 죽인다.

그래서 `run_news.bat` 은 ASCII 로만 쓰고 한글 설명은 `.py` 독스트링에 둔다.
`run_auto.bat` 은 한글 주석이 있지만 짧아서 우연히 살아남은 것이므로
**수정하지 말 것** — 건드리면 깨질 수 있고, 실전 자동화가 걸려 있다.

검사:
```powershell
$b=[IO.File]::ReadAllBytes("run_news.bat"); ($b | ? {$_ -gt 127}).Count   # 0 이어야 함
```

## 주의

- 본 저장소는 **과거 데이터 기반 통계 분석**이며 투자 권유가 아니다.
- 생존편향은 2024~2026년분 상폐 84종목을 편입해 보정했다(영향 0.01%p 미만). **2015~2023년 구간은 미보정** (REPORT.md §6).
- 네이버·Yahoo 비공식 API에 의존한다. 스키마가 바뀌면 `fetch_*` 수정이 필요하다.
- **결론 요약:** 검증한 25개 단타 기법 중 실전 체결 제약까지 반영하면 살아남는 것이 없다. 장중 기법은 구조적으로(장중 기대수익 음수, 12/12개년), 매일 하는 오버나이트 기법은 수익의 56.8%가 매수 불가능한 상한가 종목에서 나오기 때문이다.
- **단 하나의 예외**는 §4.11~4.16의 휴장 프리미엄 규칙이다 — 휴장이 긴 날(주말·연휴 전날)의 종가 매수 → 재개일 시가 매도. 12개년 전부 양수, 연 19.9%. 전진분석(9/9 표본외 흑자), 파라미터 격자(20개 조합 전부 유의), 미국 시장 재현(+0.35%p)을 통과했다.
- **인과는 규명됐다(§4.15·4.17·4.18): '금요일 효과'라는 것은 없다.** 휴장일수를 통제하면 요일 효과가 사라지고, 그 '시간'조차 진짜 변수가 아니다 — 주말이 갭을 키우는 것은 **크게 오른 종목에 한해서**이고(교차항 한국 +2.17%p t=7.4, 미국 +1.17%p t=4.4), 평범한 종목은 주말이 오히려 불리하다.
- **작동 원리는 '주목도'가 아니라 '추세 증폭'이다.** 주목도 가설의 핵심 예측(의외성이 클수록 커야 한다)이 정반대로 나왔다 — 조용하다 튄 종목(+0.56%p)보다 **이미 오르던 종목(+1.11%p)** 이 크고, 직전에 빠지던 종목은 음수(-1.15%p).
- 기각된 가설 8개: 미국장 스필오버 · 지수 수준 현상 · 개인 비중 · 미해소 수요 누적 · 주말 리스크 프리미엄 · 달력시간 모멘텀 · 가격제한폭 · 의외성(주목도).
- **네이버 검색량은 Client ID 발급이 필요하다** (developers.naver.com, 무료). 공개 AJAX·뉴스 총건수·종목토론방은 전부 막혀 있다.
- 다만 두 조건에 의존한다: **종가 동시호가 가격을 정확히 받아야 하고**(30분 일찍 사면 엣지 소멸), **한국의 오버나이트 기저선이 양수여야 한다**(미국은 음수라 같은 프리미엄이 있어도 수익 불가).
