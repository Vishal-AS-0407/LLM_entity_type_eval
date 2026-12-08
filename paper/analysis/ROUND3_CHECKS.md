# Checks for the final blind review (1 Dec 2026)

## 1. Missed GENIA cell_line mentions that contain a shorter predicted string

Main prompt, fuzzy alignment as in the scorer. A predicted string counts if it is a whole-word part of the gold string, at least three characters long and not equal to it.

| Model | cell_line gold | missed (fuzzy) | missed with a shorter prediction inside | examples |
|---|---|---|---|---|
| Qwen3.8-27B | 494 | 327 | 246 | b or hela cells → hela; b-cell line → b-cell; hela cells → hela; jurkat t cells → jurkat; human im-9 lymphocytes → im-9 |
| gpt-oss-120b | 494 | 325 | 221 | b or hela cells → hela; hela cells → hela; jurkat t cells → jurkat; human im-9 lymphocytes → im-9; im-9 cells → im-9 |

## 2. Gold strings with more than one type within a unit (collapsing keeps the first type)

| Label set | Distinct gold strings | With more than one type |
|---|---|---|
| scierc | 1509 | 0 |
| docred | 19366 | 104 |
| genia | 8373 | 1 |
| crossner_ai | 1521 | 0 |
| crossner_literature | 2099 | 3 |
| crossner_music | 2640 | 6 |
| crossner_politics | 3409 | 4 |
| crossner_science | 2478 | 1 |

## 3. GENIA fuzzy detection margin over GLiNER-large at 0.3, resampling blocks of consecutive sentences

Block size 1 is the bootstrap used in the paper. 5000 resamples, seed 42.

| Model | Block size | Blocks | Difference | 95% interval | P |
|---|---|---|---|---|---|
| Qwen3.8-27B | 1 | 3856 | +0.012 | [+0.003, +0.022] | 0.0088 |
| Qwen3.8-27B | 5 | 772 | +0.012 | [+0.002, +0.022] | 0.0156 |
| Qwen3.8-27B | 10 | 386 | +0.012 | [+0.002, +0.022] | 0.0172 |
| Qwen3.8-27B | 20 | 193 | +0.012 | [+0.003, +0.022] | 0.0128 |
| gpt-oss-120b | 1 | 3856 | -0.015 | [-0.025, -0.006] | 0.0012 |
| gpt-oss-120b | 5 | 772 | -0.015 | [-0.026, -0.006] | 0.0020 |
| gpt-oss-120b | 10 | 386 | -0.015 | [-0.025, -0.005] | 0.0028 |
| gpt-oss-120b | 20 | 193 | -0.015 | [-0.026, -0.005] | 0.0048 |

Order check: 0.264 of consecutive sentence pairs share a gold string, against 0.005 of random pairs, so the copy keeps the sentences of an abstract together.

## 4. Second model, main prompt: margins with the re-sent empty replies scored as empty

| Label set | Units re-sent | Score | Margin as reported | Margin with those units empty |
|---|---|---|---|---|
| scierc | 5 | det_fuzzy | +0.082 [+0.054, +0.110] | +0.060 [+0.023, +0.094] |
| scierc | 5 | conf_fuzzy | +0.092 [+0.059, +0.128] | +0.079 [+0.037, +0.120] |
| docred | 1 | det_fuzzy | +0.048 [+0.041, +0.055] | +0.048 [+0.040, +0.055] |
| docred | 1 | conf_fuzzy | +0.027 [+0.019, +0.035] | +0.026 [+0.018, +0.034] |
| crossner_ai | 4 | det_fuzzy | +0.090 [+0.068, +0.113] | +0.087 [+0.064, +0.110] |
| crossner_ai | 4 | conf_fuzzy | +0.112 [+0.078, +0.147] | +0.110 [+0.074, +0.145] |
| crossner_science | 2 | det_fuzzy | +0.054 [+0.036, +0.070] | +0.048 [+0.028, +0.066] |
| crossner_science | 2 | conf_fuzzy | +0.122 [+0.093, +0.150] | +0.122 [+0.093, +0.151] |

## 5. Main model, main prompt: margins on the units that needed no second request

| Label set | Units kept | Score | Margin on all units | Margin on units kept | Strongest extractor on units kept |
|---|---|---|---|---|---|
| scierc | 78 of 100 | det_fuzzy | +0.107 [+0.082, +0.133] | +0.109 [+0.082, +0.135] | GLiNER2 at 0.1 |
| scierc | 78 of 100 | conf_fuzzy | +0.117 [+0.085, +0.149] | +0.114 [+0.080, +0.148] | GLiNER2 (descriptions) at 0.2 |
| docred | 511 of 998 | det_fuzzy | +0.076 [+0.069, +0.082] | +0.069 [+0.060, +0.078] | spaCy at - |
| docred | 511 of 998 | conf_fuzzy | +0.062 [+0.055, +0.071] | +0.060 [+0.049, +0.072] | GLiNER2 (descriptions) at 0.5 |
