---
name: fix-eval
description: Diagnose and fix failing sales analyst evals. Use when an eval
  question fails or the agent returns a wrong answer.
---

# Fix a failing eval

1. Run `.venv/bin/python evals/run_evals.py` and note the overall score and failures.
2. For each failure, compare the agent's answer, and the tool calls behind it, with the
   expected answer. Say in one sentence why it is wrong before changing anything.
3. Check that the expected answer is itself correct. If it looks wrong,
   stop and ask me. Do not edit questions.yaml yourself.
4. Apply the first fix that addresses the cause:
   a. Wrong number from a tool: write a failing test, then fix the function in agent/tools.py
   b. Wrong tool or arguments: improve that tool's description in agent/tools.py
   c. Misread question or business term: add a line to DEFINITIONS in agent/prompts.py
   d. Wrong approach: add an example to agent/prompts.py that is not an eval question
5. Make one change at a time, then rerun all the evals, not just the failure.
6. If the score drops elsewhere, undo the change and try another fix.
7. Report the cause, the change, and the score before and after.
