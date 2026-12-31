# Lab 12: Self-improving agent (eval-driven prompt optimization)

**Goal:** close the loop. Instead of tweaking prompts by hand and eyeballing results, build an agent system that
**measures itself, diagnoses its own failures, rewrites its own instructions, and proves the change helps** on data it
never trained on. This is how strong AI teams work, and few agent builders can demo it end to end.

## Why this is an edge
Most agent demos stop at "it works on my three examples". This lab shows the skills that separate a prototype from a
system you can trust and keep improving:

| Skill | Where it shows up |
|---|---|
| Evals as the source of truth | every decision is a LangSmith experiment, never a vibe |
| Overfitting awareness | train/test split; the optimizer never sees the test questions |
| Noise awareness | `MIN_GAIN`: an LLM judge is noisy, so tiny "wins" are rejected |
| Meta-prompting | an LLM writes prompts for another LLM, constrained to fix *behaviours*, not memorize answers |
| Durable long-running jobs | the optimizer is a checkpointed LangGraph; kill it and it resumes where it stopped |
| Prompt versioning | the winner is saved and pushed to the LangSmith prompt hub, ready for apps to pull |
| Audit trail | every attempt (accepted or rejected) is in `history` and in LangSmith with its prompt as metadata |

## How it works
```
START → evaluate_baseline ─┐
                           ├─(score ≥ 0.99 or MAX_ITERS)→ final_test → END
          ┌────────────────┘
          ↓
       propose  ──→  evaluate_candidate ─(accept only if ≥ best + MIN_GAIN)─┐
          ↑                                                                 │
          └─────────────────────────────────────────────────────────────────┘
```
1. **evaluate_baseline** runs the lab 02 support agent with a deliberately weak prompt (`"You are a helpful assistant."`)
   on the **train** split using lab 10's evaluators (trajectory, key facts, LLM judge).
2. **propose**: a meta-LLM gets the current best prompt, a failure report (question, expected answer, actual answer,
   tools used, which checks failed and why), and the list of earlier rejected ideas. It returns a diagnosis and a full new prompt.
3. **evaluate_candidate** re-runs the train experiment. The candidate becomes the new best only if it beats the best by `MIN_GAIN`.
4. **final_test** runs baseline and best on the held-out **test** split. *This* is the number you report.

The optimizer is itself an agentic system: an LLM in a loop, using an experiment harness as its tool, with a
state machine and a stopping rule.

## Run it
Needs `LANGSMITH_API_KEY`, `LANGSMITH_TRACING=true` and `pip install -r requirements.txt` (for the SQLite checkpointer).
```powershell
python -m labs.lab12_self_improving.main                    # run (or resume) optimization "optimizer-1"
python -m labs.lab12_self_improving.main --thread run-2     # fresh run
```
Press Ctrl+C during an iteration, then run the same command again: it resumes from the last completed step
(`optimizer.db`). Cost: about 6–7 experiments × 5–6 examples × a few LLM calls each. Use
`LAB_MODEL=anthropic:claude-haiku-5-5` for cheap practice runs.

Then in LangSmith:
1. Datasets & Experiments → `kestrel-support-optimizer`: select the `opt-baseline-test` and `opt-best-test`
   experiments → **Compare**. Find the examples that flipped from fail to pass.
2. Open an `opt-iter*` experiment's metadata to see the exact prompt it tested.
3. Tracing → `prompt_optimizer` run: the whole optimization as one trace tree.
4. Prompts → `kestrel-support-system`: the versioned winner.

## Read the results critically
- **Train went up but test didn't?** You overfit. The prompt learned the train questions, not the behaviour. Check the
  diagnosis text for example-specific rules.
- **Scores jump around between identical runs?** That's judge and model noise. Use `num_repetitions=3` in
  `client.evaluate` and raise `MIN_GAIN`.
- **With 5 test examples, one flip is 20 points.** Small eval sets give big, unreliable swings. Grow the dataset
  before trusting small differences.

## Exercises
1. **Use it in production.** Change lab 02's `build_agent` to pull the prompt with
   `client.pull_prompt("kestrel-support-system")` and fall back to the hard-coded prompt if the hub is unreachable.
2. **CI regression gate.** Write `gate.py` that evaluates the current hub prompt on the test split and exits non-zero
   if the score drops below a threshold. Run it in GitHub Actions on every PR.
3. **Multi-candidate search.** Have `propose` return 3 candidates and fan them out with `Send` (lab 08) so they're
   evaluated in parallel. Keep the best one. Compare cost and gains with the greedy version.
4. **Human approval before promotion.** Add an `interrupt` (lab 07) before pushing to the hub, showing the prompt
   diff and the test scores.
5. **Optimize more than the prompt.** Let the proposer also choose the model (`claude-haiku-5-5` vs `claude-opus-5-6`)
   and add a cost evaluator (total tokens from the run's `usage_metadata`). Optimize for quality per dollar.
6. **Guard against reward hacking.** Add an evaluator that fails answers longer than 120 words. Does the optimizer
   start padding answers to satisfy the "key facts" check? What does that teach you about proxy metrics?

## Check yourself
- Why is the test split never shown to the proposer?
- Why can't you trust a +0.01 gain from a single run?
- What would go wrong if the proposer were allowed to see the expected answers verbatim and copy them into the prompt?
