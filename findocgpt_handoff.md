# findocgpt: Eval Review and Cross-Year Fix Handoff (v2, 2026-12-01)

Every claim is tagged **[verified]** (seen in data/code pasted) or **[hypothesis]**.

---

## 0. How to work with me
- Brutally honest, no flattery. Challenge assumptions, call out flaws.
- Code changes: exact file, exact location, add/replace/remove, resulting code. No "update the relevant function". If I don't have the file, ask. Don't guess.
- Code goes inline in chat (not as files). PowerShell syntax, not bash. I'm on Windows; `jq` is not installed, use `python -` with PowerShell here-strings.
- `/caveman` mode: terse. Send line ranges, not whole files.
- ALWAYS check which golden file I actually ran before editing a golden. I ran `golden_qa.v6.jsonl`. Mistakes here cost me.
- Groq free-tier TPM and a daily token cap are real constraints. Do not suggest big reruns casually.

## 1. Project
findocgpt: multi-agent RAG over SEC 10-Ks. Pipeline: entity_resolution -> query_decomposer -> year_resolution -> retrieval -> evidence_guard -> numeric_verification -> synthesis -> answer_verifier. Drift path: retrieval (full 1A/1C sections) -> drift_agent -> synthesis -> answer_verifier.
Files: `src/findocgpt/agents/*`, `src/findocgpt/eval/e2e_scoring.py`, `scripts/run_e2e_eval.py`, `scripts/summarize_e2e.py`, `data/eval_sets/golden_qa.v{4,5,6}.jsonl`.
Note: `synthesis.py`, `supervisor.py`, `drift_agent.py` contain 1000+ lines of commented-out old versions before the live code (synthesis live code starts ~line 1118). Delete them. Risk of editing the wrong copy.

## 2. Baseline numbers (rescored, source docs/e2e_results_v6.rescored.jsonl, n=50) [verified]
strict_pass 29/50 (58%, CI 44-71). answered 46/50. verified 40/50. gold_in_evidence 45/50 (90%) but **gold_all_in_evidence 42/50 (84%)**. cite_hit 31/50 but **cite_all_gold 28/50 (56%)**. citation_alt_ok = 7 (24% of passes cite a non-gold chunk: hand-check). hallucination 0/44 and faithfulness 1.0 are partly refusal artifacts. cross_year 2/13 (15%, CI 4-42%).
Resume: do NOT quote these until a clean single-run rerun. Don't quote cross_year as strength. 13 cross-year rows are split=test: fixing against them contaminates the score; build dev set `golden_qa.v7.jsonl` (>=30 qs) before final measurement.

## 3. CORRECTIONS to the earlier handoff [verified]
- Original handoff table was wrong. The 13 cross_year rows in the v6 file are: g4_002, 003, 006, 008, 009, 010, 014, 016, 022, 025, 028, 030, 031. g4_001/007/013/018/020/032 are NOT cross_year here.
- Cross-year passes are g4_006 and g4_025 only (matches 2/13). g4_014 has answer_ok=true but 6 `[unverified:` markers so strict fails.
- g4_006 is a pass (163k -> 221k MSFT employees), not a refusal.
- `cite_hit` = ANY gold parent cited (not both years). `cite_coverage` holds the fraction.
- Drift rows: only g4_009, g4_014, g4_028. Drift is ~3 of 11 failures, not the main problem. Non-drift failures: 002, 003, 008 (numeric), 010, 016, 022, 030, 031 (general).
- 4-chunk synthesis cap is by design: `fill_cap = min(7, 9000 // MIN_VIEW_CHARS(2000)) = 4`. Not the 413 retry path.

## 4. Root causes
A. **Drift routing** [verified for g4_009, g4_028]: LLM returns `drift` for non-risk topics (g4_009 revenue recognition Item 8; g4_028 opioid litigation, gold in Items 3/7/8). Supervisor then loads only 1A/1C (`item_keys = [hint] if hint in drift_sections else list(drift_sections)`), decomposer hardcodes "retrieve risk-factor evidence" stubs.
B. **Synthesis first pass not year-aware** [verified in code]: picked chunks by word overlap per sub-query with no year filter; decomposer also strips years from sub-queries. g4_031: gold parents (27,7,1),(27,7,2) in evidence but not in views (real view_drop).
C. **Excerpt window cut** [verified g4_030]: chunk (31,1,0) kept but the 1,525,000 employees sentence was cut by `_best_window`. Also gold (27,2,0) (Item 2 store counts) never retrieved: no Item 2 hint. [hypothesis] `_best_window` multi-fact slot logic drops words in >25% of units, which may strip the query's key term. Not yet confirmed.
D. **Gold/scoring ambiguity**: g4_002 "repurchases": pipeline answered shares (568,589k -> 471,419k, verifier-confirmed), gold wants $90.2B -> $76.6B. Add share figures as alternates in `gold_key_facts` or reword the question. Numeric concept classification returns None for this query (numeric_verification SKIPPED).
E. `view_drop` label over-fires on valid answers; treat as "check by hand".

## 5. Changes made so far
Eval script (`scripts/run_e2e_eval.py`, `scripts/summarize_e2e.py`):
1. `failure_stage`: `wrong_answer` now checked before citation labels; `view_drop` stage added (gold parent in evidence but not in synthesis_views, answer_ok not True), placed before the `zero citations` check.
2. `--rescore` now copies `expect_query_type` (so `misroute` works there).
3. Run stamp + `--resume` guard wired (`run_stamp`, `stamps_match`, `last_meta`, `run_meta` writes stamp). Resume refuses if code/config/golden changed. One run = one fresh `--out`.
4. summarize: skips `_meta` rows, prints `source_file`, adds `gold_all_in_evidence` and `cite_all_gold`.
Pipeline:
5. `synthesis.py`: `_format_synthesis_prompt` takes `sub_query_years`; first pass filters candidates by the sub-query's years; `_build` passes `state.get("sub_query_years")`. [verified applied via grep]
6. `query_decomposer.py`: `_RISK_TOPIC_RE = r"\brisks?\b|cyber|going concern"`; drift with no risk word demoted to general, section_hint None, stub sub_queries reset to `[query]`. [appears applied: g4_009 took the general path in the smoke run; confirm with grep]
Golden: `expect_query_type: "general"` for g4_009, g4_028 must live in **golden_qa.v6.jsonl** (was mistakenly put in v4; fixed with a script; verify with Select-String).

## 6. Smoke run status (docs/e2e_smoke_cy1.jsonl, golden v6) [verified]
Interrupted after 6 of 13 by Groq daily limit / TPM. Done: g4_002 (view_drop; gold ambiguity), g4_003 (view_drop, judge correctness 1; synthesis took 0.03s: possible LLM cache hit, [hypothesis]), g4_006 (pass), g4_008 (pass, was retrieval fail before), g4_009 (general path now, still fails: cite_hit false, judge 3), g4_010 (unverified, view_drop label). Not run: g4_014, 016, 022, 025, 028, 030, 031.
Do not quote as a score (test split, single run, partial).

## 7. Next steps (in order)
1. Verify golden fix (Select-String for expect_query_type in v6 for g4_009/g4_028).
2. After Groq token reset: run the 7 missing ids with a FRESH `--out` (no --resume): `python scripts/run_e2e_eval.py --golden data/eval_sets/golden_qa.v6.jsonl --out docs/e2e_smoke_cy2.jsonl --ids g4_014,g4_016,g4_022,g4_025,g4_028,g4_030,g4_031 --sleep 10`. Consider `--max-new`.
3. Inspect views vs gold for g4_002/003/031/030 (script: parents_of on evidence vs synthesis_views) to see if view_drop is real.
4. g4_030: need `_best_window` unit list + view text for the 1,525,000 sentence; add Item 2 section hint in decomposer prompt (already lists "2" in keys: check why not used).
5. Inspect g4_016, g4_022 (general) and g4_003 (judge correctness 1, check cache).
6. g4_014 (drift, 6 unverified markers) and g4_028 (drift loader): decide after seeing whether g4_028 now goes general.
7. Fix g4_002 gold alternates; fix numeric concept classification.
8. Build dev set golden_qa.v7.jsonl; clean single-source full rerun; judge calibration vs human labels; track refusal rate beside hallucination rate.

## 8. Paste-ready opening for the new chat
> Continuing findocgpt (SEC 10-K multi-agent RAG). Read the attached handoff fully first. Brutally honest, no flattery, /caveman. Exact file + location + code for every change, inline, PowerShell. Ask for files/ranges instead of guessing. Always confirm which golden file I ran. Current task: step 1-3 in section 7.