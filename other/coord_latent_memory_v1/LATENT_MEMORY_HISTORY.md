# Latent Memory Previous Experiments

이 문서는 `CoordMemory v1` 이전에 진행했던 SERA 계열 latent memory,
evidence re-observation 실험을 정리한 기록이다. 현재 GitHub에 올린
`coord_latent_memory_v1`은 이 실패/관찰을 바탕으로 새로 분기한 clean-room
실험이며, 기존 SERA 모듈을 직접 가져오지 않는다.

## 핵심 가설

처음 목표는 단순히 bbox 좌표를 출력하는 모델이 아니었다. 목표는 질문에 맞는
시각 증거를 찾아서 latent memory에 저장하고, 그 memory를 답변 경로에 다시
흘려주는 구조였다.

```text
image + question
    -> question-conditioned evidence selection
    -> selected crop / region re-observation
    -> latent memory write
    -> soft prefix or gated memory injection
    -> answer generation
```

즉 연구의 중심은 다음 두 가지였다.

- 질문에 맞는 evidence region을 모델 내부에서 고른다.
- 고른 evidence를 latent memory로 보존하고 답변에 사용한다.

이 방향은 VGR처럼 visible coordinate token을 parser가 읽어 crop을 replay하는
방식과 다르게, memory bank와 differentiable prefix를 통해 evidence를 내부
표현으로 전달하려는 시도였다.

## 초기 SERA 구조

초기 구조는 대략 아래와 같았다.

```text
Qwen hidden states / question hidden
    -> candidate proposal generation
    -> relevance score
    -> top-k evidence selection
    -> local crop encoding
    -> memory bank write
    -> soft evidence prefix
    -> answer path
```

관련 문서:

- `docs/SERA_ARCHITECTURE_SPEC.md`
- `docs/SERA_ATTENTION_DESIGN.md`

당시 핵심 모듈은 다음과 같았다.

| 모듈 | 의도 |
|---|---|
| `QuestionEncoder` | 질문 hidden state를 evidence 선택에 사용 |
| `StructuredRegionHead` | 후보 region / evidence box 생성 |
| `EvidenceMemoryBank` | 선택된 crop/local feature를 memory slot에 저장 |
| `SoftEvidencePrefix` | memory를 prefix token으로 변환해 답변 경로에 주입 |
| `SufficiencyVerifier` | 현재 evidence가 답변에 충분한지 판단 |

문제는 answer loss만으로는 evidence selector와 memory가 정말 질문에 맞게
학습되는지 분리해서 보기 어려웠다는 점이다.

## 실험 축별 정리

| 실험 축 | 대표 분기 | 관찰 | 결론 |
|---|---|---|---|
| direct latent memory | 초기 SERA memory 계열 | `selected_iou`, `topk_iou`가 낮고 `target_score_margin`이 불안정했다. | memory 이전에 evidence grounding 자체가 약했다. |
| stage1/stage2 분리 SFT | `new_v10`-`new_v25` 계열 | stage1 selector가 충분히 못 잡으면 stage2 memory/answer가 의미 있게 학습되지 않았다. | grounding과 memory를 너무 일찍 분리하면 error propagation이 크다. |
| v3/v4/v5/v6 계열 | evidence-aligned, adaptive/context 분기 | 일부 answer metric은 괜찮았지만 memory contribution이 명확하지 않았다. | answer accuracy와 evidence quality를 따로 봐야 한다. |
| v8 crop-fusion | `sera_v8_crop_fusion_lora_refchartqa` | 여러 benchmark에서 높은 수치를 기록했지만 prompt/crop routing 효과가 섞였다. | 성능 baseline으로는 보존하되 latent memory 검증으로 보기는 어렵다. |
| RL/GRPO 시도 | `new_v7`, `new_v8` RL 계열 | action space와 reward가 evidence 품질을 충분히 분리하지 못했다. | reliable grounding scaffold 없이 RL부터 가는 것은 불안정하다. |
| RefChartQA 중심 분기 | `refchartqa_sera_*`, `sera_chart_*` | chart-specific heuristic으로 흐르고 일반 visual CoT 방향과 거리가 생겼다. | RefChartQA는 main train보다 diagnostic/auxiliary로 두는 편이 맞다. |
| VGR-style closed loop | `sera_qwen_vgr_memory_*` | coordinate/replay 구조를 memory-bank로 변형했지만 selected IoU 병목이 남았다. | closed-loop mechanics보다 region supervision 품질이 먼저 필요하다. |
| VisCoT-7B 직접 사용 | `VisCoT-7b-336` eval | 전체 answer 성능 참고는 가능했지만 우리 selector/memory 문제를 해결하지 못했다. | 외부 모델을 그대로 붙이는 것보다 supervision source로 쓰는 편이 낫다. |

## 주요 수치와 해석

보존할 가치가 있는 역사적 baseline은 v8이다.

```text
SERA v8 crop-fusion step200
ChartQA test:      88.12%
V* test:           75.92%
ScienceQA test:    84.58%
DocVQA val ANLS:   93.02%
```

이 수치는 answer benchmark 관점에서는 의미가 있다. 다만 latent memory
방법론의 성공 근거로 쓰기에는 부족하다.

이유는 다음과 같다.

- selector가 질문에 맞는 evidence를 안정적으로 잡았다는 근거가 약했다.
- crop/prompt routing 자체가 성능에 영향을 주었을 가능성이 있다.
- memory를 제거했을 때와 비교한 causal ablation이 충분하지 않았다.
- V* diagnostic 일부 분기는 test-derived sample이 섞여 benchmark claim에
  사용할 수 없다.

따라서 v8은 "좋은 historical answer baseline"이지, "latent memory가 검증된
모델"은 아니다.

## 반복적으로 나온 실패 신호

실험 전반에서 반복된 병목은 하나였다.

```text
weak question-conditioned evidence selection
```

대표 신호:

- `selected_iou`가 낮음
- `topk_iou`가 낮음
- `target_score_margin`이 음수이거나 불안정함
- proposal은 존재하지만 질문과 맞는 proposal을 고르지 못함
- answer가 좋아져도 memory가 원인인지 prompt/crop이 원인인지 불명확함
- RefChartQA에서는 작은 chart element와 OCR 부재 때문에 supervision이 더 약해짐

이 문제 때문에 latent memory가 한 번에 너무 많은 역할을 떠안게 되었다.

```text
find evidence
+ localize evidence
+ encode crop
+ write memory
+ judge sufficiency
+ improve answer
```

각 단계가 모두 약한 상태에서 end-to-end로 밀면 answer loss가 memory와
selector를 충분히 강하게 교정하지 못했다.

## RefChartQA 관련 판단

RefChartQA는 실험 중 병목을 가장 많이 드러낸 데이터셋이었다.

관찰:

- evidence bbox가 작고 chart-specific한 경우가 많았다.
- local manifest에는 OCR token이 없었다.
- role/template 기반 후보는 center coverage는 만들 수 있었지만 tight top-k
  evidence selection에는 약했다.
- 주요 visual CoT / re-observation 논문 흐름에서 RefChartQA를 main training
  source로 쓰는 근거는 약했다.

결론:

```text
RefChartQA = diagnostic / auxiliary
not main train source
```

즉 RefChartQA를 잘 맞추는 chart-specialized heuristic을 만드는 방향은
contribution이 약하고, 범용 visual re-observation 연구 방향과도 다소 멀다.

## RL / GRPO 관련 판단

RL도 여러 차례 검토했지만, 당시 구조에서는 우선순위가 아니었다.

문제:

- action space가 evidence 선택을 충분히 표현하지 못했다.
- reward가 answer correctness와 evidence correctness를 깨끗하게 분리하지 못했다.
- proposal 자체가 약하면 policy가 좋은 action을 배울 수 없다.
- answer reward만으로는 selector가 질문 관련 crop을 고르도록 만들기 어렵다.

정리하면 RL은 폐기라기보다 순서가 뒤로 밀린 것이다.

```text
먼저 reliable grounding scaffold / teacher signal
그 다음 RL 또는 GRPO
```

## VGR와의 관계

VGR류 방법론에서 가져올 만한 핵심은 다음이다.

```text
region signal을 명시적으로 학습시키고
그 region을 다시 visual evidence로 사용하는 closed loop
```

다만 우리 방향은 VGR을 그대로 따라가는 것이 아니라, visible coordinate token을
최종 contribution으로 삼기보다 latent memory로 이어지는 안정화 scaffold로
사용하는 것이다.

차이는 다음과 같이 잡을 수 있다.

| 항목 | VGR류 접근 | 우리가 의도한 방향 |
|---|---|---|
| region 표현 | visible coordinate token / parser | coordinate-supervised latent region |
| evidence 사용 | parsed bbox replay | memory bank / soft prefix / re-observation |
| 핵심 위험 | token-parser 구조 의존 | selector/memory 학습 불안정 |
| 현재 결론 | region supervision은 유효 | 먼저 coordinate grounding을 안정화해야 함 |

## CoordMemory v1로 전환한 이유

이전 실험의 결론은 "latent memory 아이디어가 틀렸다"가 아니라,
"grounding이 약한 상태에서 memory까지 동시에 학습시키면 원인을 분리할 수
없다"에 가깝다.

그래서 `CoordMemory v1`은 문제를 더 작게 쪼갠다.

현재 clean-room v1:

```text
image + question
    -> explicit coordinate scaffold
    -> latent bbox head prediction
```

의도적으로 제외한 것:

- memory bank
- crop re-observation
- RL / GRPO
- teacher distillation
- RefChartQA-specific heuristic
- 기존 `sera.*` 모듈 의존성

먼저 확인할 질문:

```text
Qwen2.5-VL-7B가 VisCoT bbox supervision만으로
question-conditioned evidence grounding을 안정적으로 배울 수 있는가?
```

이 질문에 대한 답이 좋아야 다음 단계가 의미 있다.

## 다음 단계 기준

CoordMemory v1 이후 latent memory를 다시 붙일 때는 아래 조건을 만족해야 한다.

1. `selected_iou` 또는 latent bbox IoU가 충분히 올라야 한다.
2. answer accuracy가 아니라 evidence quality를 먼저 통과시켜야 한다.
3. memory를 붙인 버전과 제거한 버전의 causal ablation이 필요하다.
4. crop/re-observation이 answer를 올리는지, 단순 prompt 변화가 올리는지 분리해야 한다.
5. benchmark test split은 학습에 쓰지 않는다.
6. RefChartQA는 auxiliary/diagnostic으로 제한한다.
7. RL은 grounding scaffold가 안정화된 뒤 적용한다.

## 현재 연구 포지션

현재 contribution은 아래 방향으로 잡는 것이 가장 안전하다.

```text
coordinate-supervised latent evidence grounding
    -> latent memory re-observation
    -> answer refinement
```

즉 coordinate 출력은 최종 목적이 아니라, latent memory를 안정적으로 만들기 위한
학습 scaffold다. 이전 실험에서 얻은 가장 중요한 교훈은 memory 구조 자체보다
질문 조건부 evidence grounding을 먼저 검증해야 한다는 점이다.

## 관련 보존 문서

- `docs/failed_experiments_cleanup_plan_20260709.md`
- `docs/SERA_ARCHITECTURE_SPEC.md`
- `docs/SERA_ATTENTION_DESIGN.md`
- `docs/new_v7_policy_rl_design.md`
- `other/coord_latent_memory_v1/METHOD.md`
