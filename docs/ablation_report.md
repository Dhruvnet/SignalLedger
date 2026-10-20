# Retrieval Ablation Report

## TL;DR

- n = 300 questions.
- Best row by MRR: `full_pipeline` MRR **0.581** vs naive **0.459** (+0.122); R@5 0.750 vs 0.579.

## 1. Ablation

| stage | P@5 | R@5 | MRR | ΔMRR vs naive | ΔR@5 vs naive |
|---|---:|---:|---:|---:|---:|
| `naive_baseline` | 0.183 | 0.579 | 0.459 | - | - |
| `sparse` | 0.199 | 0.655 | 0.492 | +0.032 | +0.076 |
| `hybrid_rrf` | 0.221 | 0.722 | 0.531 | +0.072 | +0.142 |
| `full_pipeline` | **0.223** | **0.750** | **0.581** | +0.122 | +0.171 |

## 2. 95% bootstrap CIs

| stage | P@5 | R@5 | MRR |
|---|---:|---:|---:|
| `naive_baseline` | 0.183 [0.163, 0.203] | 0.579 [0.527, 0.632] | 0.459 [0.411, 0.508] |
| `sparse` | 0.199 [0.181, 0.217] | 0.655 [0.605, 0.705] | 0.492 [0.444, 0.540] |
| `hybrid_rrf` | 0.221 [0.203, 0.240] | 0.722 [0.673, 0.767] | 0.531 [0.486, 0.576] |
| `full_pipeline` | 0.223 [0.206, 0.241] | 0.750 [0.705, 0.794] | 0.581 [0.536, 0.626] |

## 3. Paired significance (Holm-corrected per metric)

| metric | baseline → treatment | mean Δ | p | p (Holm) | verdict |
|---|---:|---:|---:|---:|---:|
| P@5 | `naive_baseline` → `sparse` | +0.017 | 0.1056 | 0.2112 | no evidence of difference |
| P@5 | `sparse` → `hybrid_rrf` | +0.022 | 0.0089 | 0.0267 | better |
| P@5 | `hybrid_rrf` → `full_pipeline` | +0.002 | 0.7926 | 0.7926 | no evidence of difference |
| P@5 | `naive_baseline` → `full_pipeline` | +0.041 | 0.0001 | 0.0004 | better |
| R@5 | `naive_baseline` → `sparse` | +0.076 | 0.0299 | 0.0681 | no evidence of difference |
| R@5 | `sparse` → `hybrid_rrf` | +0.067 | 0.0227 | 0.0681 | no evidence of difference |
| R@5 | `hybrid_rrf` → `full_pipeline` | +0.028 | 0.2254 | 0.2254 | no evidence of difference |
| R@5 | `naive_baseline` → `full_pipeline` | +0.171 | 0.0001 | 0.0004 | better |
| MRR | `naive_baseline` → `sparse` | +0.032 | 0.2698 | 0.2698 | no evidence of difference |
| MRR | `sparse` → `hybrid_rrf` | +0.039 | 0.0899 | 0.1798 | no evidence of difference |
| MRR | `hybrid_rrf` → `full_pipeline` | +0.051 | 0.0266 | 0.0798 | no evidence of difference |
| MRR | `naive_baseline` → `full_pipeline` | +0.122 | 0.0001 | 0.0004 | better |

## 4. Retrieval misses (`full_pipeline`, R@5 = 0): 55 of 300

| question |
|---|
| g2_002 |
| g2_008 |
| g2_014 |
| g2_018 |
| g2_023 |
| g2_025 |
| g2_028 |
| g2_032 |
| g2_033 |
| g2_043 |
| g2_045 |
| g2_048 |
| g2_068 |
| g2_077 |
| g2_096 |
| g2_107 |
| g2_108 |
| g2_112 |
| g2_114 |
| g2_116 |
| g2_118 |
| g2_124 |
| g2_130 |
| g2_133 |
| g2_142 |
| g2_143 |
| g2_149 |
| g3_051 |
| g3_064 |
| g3_077 |

... 25 more.

## Caveats

- Custom metrics must not be presented as RAGAS / DeepEval metrics.
