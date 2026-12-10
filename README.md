# PyTorch mini-GPT — Causal Attention과 FlashAttention

작은 GPT를 PyTorch로 처음부터 직접 만드는 프로젝트입니다. BPE 토크나이저부터 감성 분류까지 구현했고, 그중 **Causal Attention의 마스킹 방식**과 **FlashAttention**을 더 깊이 정리했습니다.

```text
byte-level BPE -> Dataset/Embedding -> Attention -> TransformerBlock -> GPTModel -> 감성 분류
```

> 마스킹 방식은 **무엇을 가릴지**를 정하고, FlashAttention은 **어떻게 계산할지**를 정합니다.

| 항목 | 내용 |
|---|---|
| 구현 | Day 1~8 (BPE · Dataset · Attention · Transformer · GPT · 감성 분류) |
| 테스트 | 84 passed |
| FlashAttention | 직접 구현하지 않고 원리와 적용 시 Trade-off를 정리 |

## 목차

1. [구현 범위](#1-구현-범위)
2. [빠른 시작](#2-빠른-시작)
3. [Causal Attention](#3-causal-attention)
4. [마스킹 방식 비교](#4-마스킹-방식-비교)
5. [FlashAttention](#5-flashattention)
6. [우리 코드에 적용한다면](#6-우리-코드에-적용한다면)
7. [검증 결과](#7-검증-결과)
8. [문서와 참고 자료](#8-문서와-참고-자료)

---

## 1. 구현 범위

| Day | 파일 | 구현 대상 |
| ---: | --- | --- |
| 1 | - | 개념, 환경, 데이터 준비 |
| 2 | `src/bpe.py` | `get_pair_counts`, `merge_pair`, `BPETokenizer.train` 병합 루프 |
| 3 | `src/dataset.py` | `GPTDatasetV1.__init__` 슬라이딩 윈도 |
| 4 | `src/attention_practice.py` | `scaled_dot_product_attention` |
| 5 | `src/attention.py` | `MultiHeadAttention.forward` |
| 6 | `src/model.py` | `LayerNorm.forward`, `FeedForward.layers`, `TransformerBlock.forward` |
| 7 | `src/model.py`, `src/train.py` | `GPTModel.forward`, `generate_text_simple`, `calc_loss_batch` |
| 8 | `src/finetune.py` | `prepare_for_classification`, `last_token_logits` |

---

## 2. 빠른 시작

```bash
pip install -r requirements.txt
python download_data.py      # NSMC 데이터를 data/에 저장

pytest tests/ -v
python tools/selfcheck.py --all
```

모든 명령은 프로젝트 루트(`README.md`가 있는 폴더)에서 실행합니다.
Windows에서 `selfcheck.py`가 한글 출력 때문에 종료되면 먼저 `PYTHONUTF8`을 설정합니다.

```powershell
$env:PYTHONUTF8 = 1
```

---

## 3. Causal Attention

![전체 흐름](docs/images/forward-flow.svg)

- 실선 : Forward · 점선 : 검증을 위한 Weight 반환 · 노란색 : Causal Mask
- 핵심 코드 세 줄 (`src/attention_practice.py`, `src/attention.py`)

```python
mask = self.mask.bool()[:T, :T]                               # context_length × context_length 버퍼를 잘라 씀
attn_scores = attn_scores.masked_fill(mask, float("-inf"))    # True(미래 위치)를 -∞로
attn_weights = torch.softmax(attn_scores / D ** 0.5, dim=-1)  # exp(-∞) = 0
```

### 3.1 누가 누구를 볼 수 있나

`[나는, 오늘, 학교에, 간다]` 네 token의 경우

| Query ＼ Key | 나는 | 오늘 | 학교에 | 간다 |
|---|:---:|:---:|:---:|:---:|
| **나는** | 🟩 | ⬛ | ⬛ | ⬛ |
| **오늘** | 🟩 | 🟩 | ⬛ | ⬛ |
| **학교에** | 🟩 | 🟩 | 🟩 | ⬛ |
| **간다** | 🟩 | 🟩 | 🟩 | 🟩 |

🟩 참고 가능　⬛ 차단 (`mask = True`, 미래 위치)

- 미래 Token을 보면 정답을 미리 보는 셈이므로, 대각선 위쪽을 차단합니다.
- 대각선(자기 자신)은 가리지 않습니다. 그래서 모든 행에 참고할 위치가 최소 하나 남습니다.

### 3.2 버려지는 계산

⬛ 칸도 일단 Score를 **계산한 뒤** 버립니다. T가 커질수록 버리는 비율은 50%에 가까워집니다.

| T | 전체 칸 | 버려지는 칸 | 버려지는 비율 |
|---:|---:|---:|---|
| 4 | 16 | 6 | `███████░░░░░░░░░░░░░` 37.5% |
| 8 | 64 | 28 | `█████████░░░░░░░░░░░` 43.8% |
| 64 | 4,096 | 2,016 | `██████████░░░░░░░░░░` 49.2% |
| 1,024 | 1,048,576 | 523,776 | `██████████░░░░░░░░░░` 49.95% |

(버려지는 칸 = `T(T-1)/2`, 비율 = `(T-1) / (2T)`)

---

## 4. 마스킹 방식 비교

| 방식 | 표현 (무엇을 저장) | 적용 (언제·어떻게) | 계산하는 Score |
|---|---|---|---|
| 곱셈 후 재정규화 | 0/1 행렬 | Softmax 뒤에 곱하고 행 합으로 다시 나눔 | T×T 전체 |
| Boolean Masking (**이 프로젝트**) | True/False (`context_length²` 버퍼) | True 위치를 -∞로 채운 뒤 Softmax | T×T 전체 |
| Additive Masking | 0/-∞ 행렬 | Score에 더한 뒤 Softmax | T×T 전체 |

- 세 방식 모두 결과는 같습니다 : 미래 Weight = 0
- 차이는 **무엇으로 표현하고(True/False, 0/-∞) 언제 적용하는가(Softmax 전, 후)** 입니다.
- Boolean과 Additive는 서로 다른 알고리즘이 아닙니다. 이 프로젝트는 **Boolean으로 표현하고 -∞로 적용**합니다.
- PyTorch의 `F.scaled_dot_product_attention`에서 `is_causal=True`는 별도의 마스킹 방식이 아니라 "인과적 마스킹을 적용하라"는 옵션입니다.

주의할 점은 세 가지입니다.

![마스킹에서 주의할 점](docs/images/checks-flow.svg)

### 4.1 -∞를 쓰는 이유

차단할 위치의 Score를 -∞로 만들면 Softmax 뒤 Weight가 정확히 0이 됩니다. 0으로 채우면 `exp(0) = 1`이라 Weight가 남습니다.

Score `[2.0, 1.5, 3.0, 2.5]`에서 뒤의 두 칸이 미래일 때, **Softmax 이전에** 그 위치를 -∞ 또는 0으로 만들면

```text
-∞로 차단   Softmax 결과
  1번째  ████████████░░░░░░░░  0.62
  2번째  ████████░░░░░░░░░░░░  0.38
  3번째  ░░░░░░░░░░░░░░░░░░░░  0.00   ← 정확히 0
  4번째  ░░░░░░░░░░░░░░░░░░░░  0.00

0으로 차단  Softmax 결과
  1번째  ███████████░░░░░░░░░  0.53
  2번째  ██████░░░░░░░░░░░░░░  0.32
  3번째  █░░░░░░░░░░░░░░░░░░░  0.07   ← 미래로 정보가 샘
  4번째  █░░░░░░░░░░░░░░░░░░░  0.07   ← 미래로 정보가 샘
```

### 4.2 True의 의미는 API마다 다르다

같은 Boolean Mask를 넘겨도 True의 의미가 반대일 수 있습니다. Shape가 맞으면 오류 없이 정반대로 동작합니다.

| 사용처 | `True`의 의미 | 우리 mask를 그대로 넣으면 |
|---|---|---|
| 이 프로젝트 (`masked_fill`) | **가린다** | 과거만 참고 (정상) |
| PyTorch `F.scaled_dot_product_attention`의 `attn_mask` | **참고한다** | 과거를 가리고 미래만 참고 (정반대) |

그래서 API 문서를 확인하고, Weight나 출력 **값으로 검증**해야 합니다.

### 4.3 행 전체가 가려지면 nan

한 행이 전부 -∞이면 Softmax 분모가 0이 되어 `nan`이 나옵니다.

- Causal Mask만 쓰면 대각선이 남아 생기지 않습니다.
- Padding Mask를 함께 쓰면(예: 왼쪽 Padding) 한 행이 전부 -∞가 될 수 있습니다.

---

## 5. FlashAttention

마스킹 방식이 아니라 **Attention을 계산하는 커널 최적화**입니다. 이 프로젝트에서는 직접 구현하지 않고 원리를 정리했습니다.

### 5.1 병목은 연산이 아니라 메모리 이동

기존 Attention은 T×T Score와 Weight를 GPU 메모리(HBM)에 썼다가 다시 읽습니다. 이 읽고 쓰는 비용이 큽니다.

![기존 Attention과 FlashAttention의 계산 흐름](docs/images/flash-vs-standard.svg)

T×T Score를 저장하는 데 필요한 메모리 (계산 예시 : fp16, 헤드 1개, 배치 1개)

| T | Score 행렬 크기 | 필요한 메모리 | 1,024 대비 |
|---:|---|---:|---:|
| 1,024 | 1,024² | 2 MiB | 1배 |
| 4,096 | 4,096² | 32 MiB | **16배** |
| 16,384 | 16,384² | 512 MiB | **256배** |

T가 4배가 되면 메모리는 16배가 됩니다. 여기에 헤드 수와 배치 크기가 곱해집니다.

- **Online Softmax** : 블록을 하나씩 볼 때마다 최댓값과 합을 갱신하며 이어서 계산합니다. 그래서 전체 행을 한 번에 펼치지 않아도 같은 결과가 나옵니다.
- **Exact Attention** : Attention의 수학적 결과를 근사하지 않습니다. 다만 부동소수점 연산 순서와 정밀도 차이로 미세한 오차는 생길 수 있습니다.

### 5.2 Causal Mask와 만나면 — 지우지 않고 건너뛴다

블록 4×4로 나눈 Causal Attention (개념도. 실제 블록 크기와 처리 방식은 커널 구현에 따라 다릅니다)

| Query 블록 ＼ Key 블록 | 1 | 2 | 3 | 4 |
|---|:---:|:---:|:---:|:---:|
| **1** | 🟨 | ⬜ | ⬜ | ⬜ |
| **2** | 🟩 | 🟨 | ⬜ | ⬜ |
| **3** | 🟩 | 🟩 | 🟨 | ⬜ |
| **4** | 🟩 | 🟩 | 🟩 | 🟨 |

🟩 전부 계산 (Mask 불필요)　🟨 계산 + 대각선 Mask 적용　⬜ **건너뜀 (계산하지 않음)**

| 비교 | 명시적 마스킹 | FlashAttention |
|---|---|---|
| 계산 | T×T Score 전체 | 블록 단위 |
| 미래 위치 | Mask로 **제거** | 미래 블록은 **건너뜀** |
| 비유 | 다 쓴 뒤 지우개로 지움 | 처음부터 쓰지 않음 |
| T×T Score·Weight 저장 | 중간 결과로 HBM에 저장 | 저장하지 않음 |
| 전체 Attention Weight 출력 | ✅ 가능 | ❌ 전체 행렬을 출력하지 않음 |

---

## 6. 우리 코드에 적용한다면

PyTorch에서는 Day 4 함수의 계산을 다음 한 줄로 바꿀 수 있습니다.

```python
context_vec = F.scaled_dot_product_attention(queries, keys, values, is_causal=True)
```

이 줄이 FlashAttention을 **직접 호출하는 것은 아닙니다.** GPU, dtype, 입력 크기 같은 조건이 맞을 때 PyTorch가 FlashAttention 커널을 선택할 수 있습니다.

![명시적 Mask와 FlashAttention의 Trade-off](docs/images/tradeoff.svg)

- 이 프로젝트의 테스트는 `return_attention_weights=True`로 Weight를 받아 **행 합 = 1, 미래 Weight = 0, 대각선은 가리지 않음**을 직접 확인합니다.
- FlashAttention은 전체 Weight 행렬을 출력하지 않으므로 이런 직접 검사는 어렵습니다.
- 대신 **출력(Context Vector) 기준 검증**은 가능합니다. 미래 Token을 바꿔도 과거 출력이 같은지, 명시적 Mask 구현의 출력과 `torch.allclose`로 같은지 비교합니다.
- 학습·디버깅에는 명시적 Mask를 쓰고, 두 방식의 출력이 같은지 확인한 뒤 긴 입력의 속도·메모리가 중요할 때 FlashAttention으로 교체하는 방향이 적절합니다.

---

## 7. 검증 결과

| 검증 | 결과 |
| --- | --- |
| 전체 테스트 | ✅ 84 passed |
| Day 4 `scaled_dot_product_attention` | ✅ `tests/test_attention_practice.py` 10 passed |
| Day 5 `MultiHeadAttention` | ✅ `tests/test_attention.py` 12 passed |
| 미래 차단 | ✅ `test_future_weights_are_zero` · `test_changing_future_does_not_change_past` |
| Additive Masking과 출력 비교 | ⬜ 미실험 |
| FlashAttention(`is_causal=True`)과 출력 비교 | ⬜ 미실험 |
| 속도·메모리 | ⬜ 미실험 (GPU 필요) |

실험한다면 주의할 점

- CPU 버전 PyTorch에서는 GPU용 FlashAttention 커널의 효과를 측정할 수 없습니다.
- `scaled_dot_product_attention`을 불렀다고 FlashAttention이 쓰였다고 가정하면 안 됩니다.
- 출력값에 미세한 차이가 생길 수 있으므로 `torch.allclose`로 비교합니다.

---

## 8. 문서와 참고 자료

**프로젝트 문서**

- [REPORT.md](REPORT.md) : 판단 근거 · 검증 · 오류와 해결
- [docs/learning-log/](docs/learning-log/) : 사람별 하루 학습 기록
- [HINTS.md](HINTS.md) : 구현 힌트

**참고 자료**

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [PyTorch Scaled Dot Product Attention](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
