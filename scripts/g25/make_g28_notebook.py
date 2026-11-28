"""Generate kaggle_assets/g28/ : G28 = the G25c adapter on the 243 held-out hard FreshSWE-Py tasks (rule pre-registered in docs/STRATEGY.md, 2026-11-28).

Why: G27 found that of its 320 paired tasks, 243 are in neither the G25c nor the G26b training set, and the base E4B solves only 7 / 8 / 6 of them
(c4096 / t1024 / t512, 2.9%), close to the hidden-repo rate (LB 3-6%). The question the leaderboard cannot answer (0.03 vs 0.06 = ~2 public tasks):
does the post-trained adapter solve unseen hard tasks the base cannot?

Derived from the generated G26a notebook (G25c adapter arm sha-checked, vLLM + LoRA + capture proxy, adapter-effect + smoke gates, FreshSWE-Py
pool with the G25a per-task environments) by exact-string edits, each asserted. Only the task list (data_extra/g28_heldout_ids.json, from the G27
summaries), the round tags and the time limits change.
Usage: python scripts/g25/make_g28_notebook.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = json.loads((ROOT / "kaggle_assets" / "g26a" / "g26a.ipynb").read_text(encoding="utf-8"))
SRC_META = json.loads((ROOT / "kaggle_assets" / "g26a" / "kernel-metadata.json").read_text(encoding="utf-8"))
HELD = json.loads((ROOT / "data_extra" / "g28_heldout_ids.json").read_text(encoding="utf-8"))
assert len(HELD) == 243 == len(set(HELD)), len(HELD)
OUT = ROOT / "kaggle_assets" / "g28"
OUT.mkdir(parents=True, exist_ok=True)
BUDGET_MIN, CHUNK_STOP_MIN, CHUNK = 250, 205, 49


def sub(s, old, new, count=1):
    assert s.count(old) == count, f"expected {count} x {old[:80]!r}, found {s.count(old)}"
    return s.replace(old, new)


cells = SRC["cells"]
txt = {i: "".join(c["source"]) for i, c in enumerate(cells)}
SETUP, EVAL = 3, 13

s = txt[SETUP]
s = sub(s, "G3 = WORK / 'g26a'", "G3 = WORK / 'g28'")
s = sub(s, "'g26a_summary.json'", "'g28_summary.json'")
s = sub(s, "BUDGET_MIN = 400", f"BUDGET_MIN = {BUDGET_MIN}")
txt[SETUP] = s

s = txt[EVAL]
a = s.index("# ---- G26a: adapter rollouts")
head, tail = s[:a], s[a:]
tail = sub(tail, "# ---- G26a: adapter rollouts over the FreshSWE-Py tasks, G25b-unsolved first, chunks of 50, no new chunk after CHUNK_STOP_MIN\n",
           "# ---- G28: the G25c adapter on the 243 held-out hard FreshSWE-Py tasks (in neither training set), chunks of 49, no new chunk after CHUNK_STOP_MIN\n")
tail = sub(tail, "CHUNK_STOP_MIN = 362\n", f"CHUNK_STOP_MIN = {CHUNK_STOP_MIN}\n")
tail = sub(tail, "_un = sorted(set(FRESH_IDS) - SOLVED_G25B); random.Random(261).shuffle(_un)\n_so = sorted(SOLVED_G25B); random.Random(262).shuffle(_so)\n",
           f"HELD = {json.dumps(HELD)}\nassert set(HELD) <= set(FRESH_IDS) and not set(HELD) & set(TRAINED), 'held-out list overlaps the training set'\n"
           "_un = list(HELD); random.Random(281).shuffle(_un); _so = []\n")
tail = sub(tail, "ORDER = _un + _so; CHUNKS = [ORDER[i:i + 50] for i in range(0, len(ORDER), 50)]", f"ORDER = _un + _so; CHUNKS = [ORDER[i:i + {CHUNK}] for i in range(0, len(ORDER), {CHUNK})]")
tail = sub(tail, "print('rollout order:', len(_un), 'G25b-unsolved then', len(_so), 'G25b-solved |', len(CHUNKS), 'chunks', flush=True)",
           "print('held-out tasks:', len(_un), '|', len(CHUNKS), 'chunks', flush=True)")
tail = tail.replace("a1_", "h_")
tail = sub(tail, "print('\\n===== G26a SUMMARY (G25c adapter rollouts on FreshSWE-Py) =====')", "print('\\n===== G28 SUMMARY (G25c adapter on 243 held-out hard FreshSWE-Py tasks) =====')")
tail = sub(tail, "print('REFERENCE: base E4B (G25b r1) solved 119/617 = 19.3%; 123 distinct over r1 + 2 chunks of r2')",
           "print('REFERENCE (G27, same 243 tasks): base E4B c4096 7, t1024 8, t512 6 (15 distinct). Rule: BETTER >= 15, SAME 5-14, WORSE <= 4')")
assert "G26a" not in tail and "a1_" not in tail
txt[EVAL] = head + tail

txt[0] = ("# G28: the G25c adapter (E4B + LoRA) on the 243 held-out hard FreshSWE-Py tasks\n\n"
          "Load the G25c adapter arm -> wiring check -> vLLM + LoRA + capture proxy -> adapter-effect + smoke gates -> 5 chunks of 49 held-out tasks.")
for i, c in enumerate(cells):
    c["source"] = txt[i].splitlines(True)
    if c["cell_type"] == "code":
        compile(txt[i], f"cell{i}", "exec")
(OUT / "g28.ipynb").write_text(json.dumps({"cells": cells, "metadata": SRC["metadata"], "nbformat": 4, "nbformat_minor": 5}, indent=1), encoding="utf-8")
meta = dict(SRC_META, id="noobhunterjay/gemma-4-g28-e4b-adapter-heldout", title="Gemma 4 G28 E4B Adapter Heldout", code_file="g28.ipynb")
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", OUT, "|", len(HELD), "tasks | watchdog", BUDGET_MIN, "min | chunk stop", CHUNK_STOP_MIN)
