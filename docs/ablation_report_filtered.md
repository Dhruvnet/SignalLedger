# Retrieval Ablation Report

## TL;DR

- n = 300 questions.
- Best row by MRR: `full_pipeline` MRR **0.808** vs naive **0.663** (+0.145); R@5 0.922 vs 0.789.

## 1. Ablation

| stage | P@5 | R@5 | MRR | ΔMRR vs naive | ΔR@5 vs naive |
|---|---:|---:|---:|---:|---:|
| `naive_baseline` | 0.210 | 0.789 | 0.663 | - | - |
| `sparse` | 0.216 | 0.825 | 0.684 | +0.021 | +0.036 |
| `hybrid_rrf` | 0.233 | 0.880 | 0.736 | +0.073 | +0.092 |
| `full_pipeline` | **0.243** | **0.922** | **0.808** | +0.145 | +0.133 |

## 2. 95% bootstrap CIs

| stage | P@5 | R@5 | MRR |
|---|---:|---:|---:|
| `naive_baseline` | 0.210 [0.195, 0.226] | 0.789 [0.745, 0.832] | 0.663 [0.618, 0.708] |
| `sparse` | 0.216 [0.201, 0.230] | 0.825 [0.784, 0.864] | 0.684 [0.640, 0.727] |
| `hybrid_rrf` | 0.233 [0.219, 0.248] | 0.880 [0.846, 0.912] | 0.736 [0.697, 0.774] |
| `full_pipeline` | 0.243 [0.229, 0.257] | 0.922 [0.894, 0.947] | 0.808 [0.773, 0.844] |

## 3. Paired significance (Holm-corrected per metric)

| metric | baseline → treatment | mean Δ | p | p (Holm) | verdict |
|---|---:|---:|---:|---:|---:|
| P@5 | `naive_baseline` → `sparse` | +0.006 | 0.3935 | 0.3935 | no evidence of difference |
| P@5 | `sparse` → `hybrid_rrf` | +0.017 | 0.0012 | 0.0036 | better |
| P@5 | `hybrid_rrf` → `full_pipeline` | +0.010 | 0.0426 | 0.0852 | no evidence of difference |
| P@5 | `naive_baseline` → `full_pipeline` | +0.033 | 0.0001 | 0.0004 | better |
| R@5 | `naive_baseline` → `sparse` | +0.036 | 0.1463 | 0.1463 | no evidence of difference |
| R@5 | `sparse` → `hybrid_rrf` | +0.056 | 0.0020 | 0.0060 | better |
| R@5 | `hybrid_rrf` → `full_pipeline` | +0.041 | 0.0120 | 0.0240 | better |
| R@5 | `naive_baseline` → `full_pipeline` | +0.133 | 0.0001 | 0.0004 | better |
| MRR | `naive_baseline` → `sparse` | +0.021 | 0.4073 | 0.4073 | no evidence of difference |
| MRR | `sparse` → `hybrid_rrf` | +0.052 | 0.0056 | 0.0112 | better |
| MRR | `hybrid_rrf` → `full_pipeline` | +0.072 | 0.0009 | 0.0027 | better |
| MRR | `naive_baseline` → `full_pipeline` | +0.145 | 0.0001 | 0.0004 | better |

## 4. Retrieval misses (`full_pipeline`, R@5 = 0): 12 of 300

| question |
|---|
| g2_025 |
| g2_096 |
| g2_116 |
| g2_142 |
| g2_143 |
| g3_153 |
| g3_244 |
| g3_299 |
| g4_013 |
| g4_014 |
| g4_030 |
| g4_033 |

## Caveats

- Custom metrics must not be presented as RAGAS / DeepEval metrics.
