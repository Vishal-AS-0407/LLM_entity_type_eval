# Missed GENIA cell_line mentions that contain a shorter predicted string

Main prompt, fuzzy alignment as in the scorer, gold collapsed to distinct strings per sentence.

| Model | cell_line gold | missed (fuzzy) | missed with a shorter prediction inside | examples |
|---|---|---|---|---|
| Qwen3.8-27B | 494 | 327 | 248 | b or hela cells → b; b-cell line → b-cell; hela cells → hela; jurkat t cells → jurkat |
| gpt-oss-120b | 494 | 325 | 221 | b or hela cells → b; hela cells → hela; jurkat t cells → jurkat; human im-9 lymphocytes → im-9 |
