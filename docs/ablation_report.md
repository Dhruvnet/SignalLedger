# Retrieval Ablation Report

## TL;DR

- n = 300 questions.
- Best row by MRR: `full_pipeline` MRR **0.795** vs naive **0.656** (+0.139); R@5 0.899 vs 0.782.

## 1. Ablation

| stage | P@5 | R@5 | MRR | ΔMRR vs naive | ΔR@5 vs naive |
|---|---:|---:|---:|---:|---:|
| `naive_baseline` | 0.207 | 0.782 | 0.656 | - | - |
| `sparse` | 0.223 | 0.857 | 0.728 | +0.072 | +0.075 |
| `hybrid_rrf` | 0.233 | 0.886 | 0.762 | +0.106 | +0.104 |
| `full_pipeline` | **0.235** | **0.899** | **0.795** | +0.139 | +0.117 |

## 2. 95% bootstrap CIs

| stage | P@5 | R@5 | MRR |
|---|---:|---:|---:|
| `naive_baseline` | 0.207 [0.192, 0.223] | 0.782 [0.738, 0.826] | 0.656 [0.610, 0.701] |
| `sparse` | 0.223 [0.210, 0.237] | 0.857 [0.821, 0.892] | 0.728 [0.688, 0.768] |
| `hybrid_rrf` | 0.233 [0.219, 0.248] | 0.886 [0.853, 0.917] | 0.762 [0.724, 0.798] |
| `full_pipeline` | 0.235 [0.221, 0.249] | 0.899 [0.869, 0.928] | 0.795 [0.757, 0.833] |

## 3. Paired significance (Holm-corrected per metric)

| metric | baseline → treatment | mean Δ | p | p (Holm) | verdict |
|---|---:|---:|---:|---:|---:|
| P@5 | `naive_baseline` → `sparse` | +0.016 | 0.0140 | 0.0420 | better |
| P@5 | `sparse` → `hybrid_rrf` | +0.010 | 0.0643 | 0.1286 | no evidence of difference |
| P@5 | `hybrid_rrf` → `full_pipeline` | +0.001 | 0.8007 | 0.8007 | no evidence of difference |
| P@5 | `naive_baseline` → `full_pipeline` | +0.027 | 0.0001 | 0.0004 | better |
| R@5 | `naive_baseline` → `sparse` | +0.075 | 0.0015 | 0.0045 | better |
| R@5 | `sparse` → `hybrid_rrf` | +0.029 | 0.0964 | 0.1928 | no evidence of difference |
| R@5 | `hybrid_rrf` → `full_pipeline` | +0.013 | 0.3056 | 0.3056 | no evidence of difference |
| R@5 | `naive_baseline` → `full_pipeline` | +0.117 | 0.0001 | 0.0004 | better |
| MRR | `naive_baseline` → `sparse` | +0.072 | 0.0052 | 0.0156 | better |
| MRR | `sparse` → `hybrid_rrf` | +0.034 | 0.0876 | 0.1448 | no evidence of difference |
| MRR | `hybrid_rrf` → `full_pipeline` | +0.033 | 0.0724 | 0.1448 | no evidence of difference |
| MRR | `naive_baseline` → `full_pipeline` | +0.139 | 0.0001 | 0.0004 | better |

## 4. Retrieval misses (`full_pipeline`, R@5 = 0): 18 of 300

| question |
|---|
| g2_023 |
| g2_028 |
| g2_096 |
| g2_107 |
| g2_114 |
| g2_142 |
| g2_143 |
| g3_051 |
| g3_087 |
| g3_153 |
| g3_170 |
| g3_244 |
| g4_013 |
| g4_014 |
| g4_026 |
| g4_030 |
| g4_032 |
| g4_033 |

## Caveats

- Custom metrics must not be presented as RAGAS / DeepEval metrics.
