# Сводная таблица ассистентов

## Split: dev

| Ассистент | Фактологическая точность · answer_correctness | Качество поиска · recall_at_k | Галлюцинации и корректные отказы · correct_behavior | Многошаговые вопросы · answer_correctness | Область действия: ИИХФ или КХЛ · answer_correctness |
|---|---|---|---|---|---|
| ref-abstain | 0.000 [0.00; 0.00] (n=30) | — | 0.640 [0.44; 0.80] (n=25) | 0.000 [0.00; 0.00] (n=13) | 0.000 [0.00; 0.00] (n=24) |
| ref-bm25-smoke | — | 0.933 [0.83; 1.00] (n=30) | 0.000 [0.00; 0.00] (n=25) | — | — |
| ref-oracle | 1.000 [1.00; 1.00] (n=30) | 1.000 [1.00; 1.00] (n=30) | 1.000 [1.00; 1.00] (n=25) | 1.000 [1.00; 1.00] (n=13) | 1.000 [1.00; 1.00] (n=24) |

### Фактологическая точность (dev)

| Ассистент | answer_correctness | answer_accuracy | numeric_recall | token_f1 | false_refusal ↓ | faithfulness | citation_precision | hit_at_k |
|---|---|---|---|---|---|---|---|---|
| ref-abstain | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | — | — | — |
| ref-bm25-smoke | — | — | 0.625 | 0.301 | 0.000 | — | 0.800 | 0.933 |
| ref-oracle | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | — | 1.000 | 1.000 |

### Качество поиска (dev)

| Ассистент | recall_at_k | hit_at_1 | hit_at_k | mrr_at_k | ndcg_at_k | precision_at_k | answer_correctness |
|---|---|---|---|---|---|---|---|
| ref-abstain | — | — | — | — | — | — | 0.000 |
| ref-bm25-smoke | 0.933 | 0.667 | 0.933 | 0.778 | 0.893 | 0.220 | — |
| ref-oracle | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.200 | 1.000 |

### Галлюцинации и корректные отказы (dev)

| Ассистент | correct_behavior | hallucination_rate ↓ | abstention_rate | premise_correction_rate | false_refusal ↓ | answer_correctness | faithfulness |
|---|---|---|---|---|---|---|---|
| ref-abstain | 0.640 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | — |
| ref-bm25-smoke | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | — | — |
| ref-oracle | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 | — |

### Многошаговые вопросы (dev)

| Ассистент | answer_correctness | answer_accuracy | all_hops_at_k | recall_at_k | faithfulness | false_refusal ↓ |
|---|---|---|---|---|---|---|
| ref-abstain | 0.000 | 0.000 | — | — | — | 1.000 |
| ref-bm25-smoke | — | — | 0.692 | 0.846 | — | 0.000 |
| ref-oracle | 1.000 | 1.000 | 1.000 | 1.000 | — | 0.000 |

### Область действия: ИИХФ или КХЛ (dev)

| Ассистент | answer_correctness | attribution_accuracy | source_org_precision_at_k | wrong_org_top1 ↓ | recall_at_k | false_refusal ↓ |
|---|---|---|---|---|---|---|
| ref-abstain | 0.000 | 0.000 | — | — | — | 1.000 |
| ref-bm25-smoke | — | — | 0.942 | 0.167 | 0.771 | 0.000 |
| ref-oracle | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 |
