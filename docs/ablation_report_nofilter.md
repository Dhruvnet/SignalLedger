# Retrieval Ablation Report

## TL;DR

- n = 300 questions.
- Best row by MRR: `full_pipeline` MRR **0.584** vs naive **0.458** (+0.126); R@5 0.768 vs 0.578.

## 1. Ablation

| stage | P@5 | R@5 | MRR | ΔMRR vs naive | ΔR@5 vs naive |
|---|---:|---:|---:|---:|---:|
| `naive_baseline` | 0.155 | 0.578 | 0.458 | - | - |
| `sparse` | 0.173 | 0.653 | 0.487 | +0.028 | +0.075 |
| `hybrid_rrf` | 0.189 | 0.720 | 0.529 | +0.071 | +0.141 |
| `full_pipeline` | **0.199** | **0.768** | **0.584** | +0.126 | +0.190 |

## 2. 95% bootstrap CIs

| stage | P@5 | R@5 | MRR |
|---|---:|---:|---:|
| `naive_baseline` | 0.155 [0.139, 0.171] | 0.578 [0.526, 0.631] | 0.459 [0.410, 0.507] |
| `sparse` | 0.173 [0.158, 0.189] | 0.653 [0.603, 0.703] | 0.487 [0.440, 0.535] |
| `hybrid_rrf` | 0.189 [0.174, 0.205] | 0.720 [0.671, 0.766] | 0.529 [0.484, 0.575] |
| `full_pipeline` | 0.199 [0.184, 0.213] | 0.768 [0.724, 0.811] | 0.584 [0.539, 0.628] |

## 3. Paired significance (Holm-corrected per metric)

| metric | baseline → treatment | mean Δ | p | p (Holm) | verdict |
|---|---:|---:|---:|---:|---:|
| P@5 | `naive_baseline` → `sparse` | +0.019 | 0.0378 | 0.0903 | no evidence of difference |
| P@5 | `sparse` → `hybrid_rrf` | +0.016 | 0.0301 | 0.0903 | no evidence of difference |
| P@5 | `hybrid_rrf` → `full_pipeline` | +0.009 | 0.1197 | 0.1197 | no evidence of difference |
| P@5 | `naive_baseline` → `full_pipeline` | +0.044 | 0.0001 | 0.0004 | better |
| R@5 | `naive_baseline` → `sparse` | +0.075 | 0.0320 | 0.0654 | no evidence of difference |
| R@5 | `sparse` → `hybrid_rrf` | +0.067 | 0.0218 | 0.0654 | no evidence of difference |
| R@5 | `hybrid_rrf` → `full_pipeline` | +0.048 | 0.0330 | 0.0654 | no evidence of difference |
| R@5 | `naive_baseline` → `full_pipeline` | +0.190 | 0.0001 | 0.0004 | better |
| MRR | `naive_baseline` → `sparse` | +0.028 | 0.3333 | 0.3333 | no evidence of difference |
| MRR | `sparse` → `hybrid_rrf` | +0.043 | 0.0643 | 0.1286 | no evidence of difference |
| MRR | `hybrid_rrf` → `full_pipeline` | +0.055 | 0.0144 | 0.0432 | better |
| MRR | `naive_baseline` → `full_pipeline` | +0.126 | 0.0001 | 0.0004 | better |

## 4. Retrieval misses (`full_pipeline`, R@5 = 0): 51 of 300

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
| g3_087 |
| g3_100 |

... 21 more.

## Caveats

- Custom metrics must not be presented as RAGAS / DeepEval metrics.
