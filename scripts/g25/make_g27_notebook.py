"""Generate kaggle_assets/g27a/ and kaggle_assets/g27b/ : G27 = paired E4B config sweep on FreshSWE-Py (rule pre-registered in docs/STRATEGY.md, 2026-11-28).

Why: the 75 public tasks cannot rank E4B configs (the same G26b adapter scored 10 then 5; LB 0.06 vs 0.03 is ~2 public solves), and the public
repos are not the hidden ones. FreshSWE-Py: 617 usable tasks from other repos with per-task pinned environments (G25a); the base E4B solves ~19%
of them (G25b r1: 119/617), so 320 paired tasks give a paired-difference SE of ~2.5 points.

Arms (all from the deployed E4B arm, submission_e4b B2; budget 8 min / 28 calls unless stated):
  c4096  control: the deployed arm unchanged (T 0.2, thinking 4096, output 8192, command timeout 150 s)
  t1024  thinking 1024 / output 4096
  t512   thinking 512 / output 4096 (= submission_e4b_t512)
  b5r    the B5 recipe on E4B: code_analyzer sub-agent removed, timeout_seconds 240, max_turns 80 (sampling as control)
Two kernels (part a / part b) split a seeded shuffle of the 617 tasks (160 each); inside a kernel every 32-task group runs all four arms
(rotated order), so a time stop cuts all arms at the same tasks. Derived from the generated G25b notebook by exact-string edits, each asserted.
Usage: python scripts/g25/make_g27_notebook.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_NB = (ROOT / "kaggle_assets" / "g25b" / "g25b.ipynb").read_text(encoding="utf-8")
BUDGET_MIN, PER_PART, GROUP, SEED = 400, 160, 32, 271


def sub(s, old, new, count=1):
    assert s.count(old) == count, f"expected {count} x {old[:80]!r}, found {s.count(old)}"
    return s.replace(old, new)


SWEEP = f'''
# ------------------------------------------------------------------ G27: paired config sweep (4 arms x the same tasks, rotated per group)
_ids = list(ALL_IDS); random.Random({SEED}).shuffle(_ids)
SWEEP_IDS = _ids[PART_IDX * {PER_PART}:(PART_IDX + 1) * {PER_PART}]
mk = ARMS_NS['make_arm']
ARM_SAMPLING = {{'c4096': SAMPLING, 't1024': dict(SAMPLING, max_output_tokens=4096, thinking_budget=1024),
                't512': dict(SAMPLING, max_output_tokens=4096, thinking_budget=512), 'b5r': SAMPLING}}
ARM_DIRS = {{'c4096': ARM, 't1024': mk(ARM, WORKING_DIR / 'arm_t1024', **ARM_SAMPLING['t1024']), 't512': mk(ARM, WORKING_DIR / 'arm_t512', **ARM_SAMPLING['t512'])}}
_b5 = WORKING_DIR / 'arm_b5r'; shutil.rmtree(_b5, ignore_errors=True); shutil.copytree(ARM, _b5)
_ay = (_b5 / 'agent.yaml').read_text(encoding='utf-8')
_tool = '  - agent_tool:\\n      config_path: sub_agents/code_analyzer.yaml\\n      skip_summarization: false\\n'
assert _ay.count(_tool) == 1, 'unexpected agent.yaml layout'
(_b5 / 'agent.yaml').write_text(_ay.replace(_tool, '').replace('name: swe_scaffold_v5_e4b_base', 'name: swe_scaffold_v6_e4b_single'), encoding='utf-8', newline='\\n')
shutil.rmtree(_b5 / 'sub_agents'); (_b5 / 'prompts' / 'analyzer.md').unlink()
_ec = (_b5 / 'eval_config.yaml').read_text(encoding='utf-8')
assert _ec.count('timeout_seconds: 150') == 1
(_b5 / 'eval_config.yaml').write_text(_ec.replace('timeout_seconds: 150', 'timeout_seconds: 240').rstrip('\\n') + '\\n  max_turns: 80\\n', encoding='utf-8', newline='\\n')
ARM_DIRS['b5r'] = _b5
for a, d in ARM_DIRS.items():
    print(a, '| budget', budget_of(d), '| sampling', (d / 'configs/sampling.yaml').read_text().replace(chr(10), ' ')[-110:], '| sub-agent', (d / 'sub_agents').is_dir())
assert budget_of(_b5) == dict(budget_of(ARM), timeout_seconds=240, max_turns=80), budget_of(_b5)
RESULTS['sweep'] = {{'part': PART, 'seed': {SEED}, 'ids': SWEEP_IDS, 'arms': {{a: str(d) for a, d in ARM_DIRS.items()}}}}; save_results()

def arm_gate(tag, arm):
    """Config gate on the arm's first round: every main-agent request carries the arm's sampling; b5r makes no sub-agent requests."""
    reqs = [r['request'] for r in CP.read_records(str(G2 / 'capture.jsonl.gz')) if r['round'] == tag]
    main = [q for q in reqs if (next((m.get('content') for m in q['messages'] if m.get('role') == 'system'), '') or '').startswith(MAIN_PFX)]
    bad = [m for q in main for m in ARMS_NS['request_matches'](q, ARM_SAMPLING[arm])]
    g = {{'requests': len(reqs), 'main_requests': len(main), 'mismatches': bad[:5], 'ok': bool(main) and not bad}}
    if arm == 'b5r':
        g['sub_agent_requests'] = len(reqs) - len(main); g['ok'] = g['ok'] and len(reqs) == len(main)
    RESULTS.setdefault('arm_gates', {{}})[arm] = g; save_results(); print('arm gate', arm, g, flush=True)
    return g['ok']

GROUP_STOP_MIN = BUDGET_MIN - 80
ORDER = list(ARM_DIRS); live = set(ORDER)
groups = [SWEEP_IDS[i:i + {GROUP}] for i in range(0, len(SWEEP_IDS), {GROUP})]
for g, ids in enumerate(groups):
    elapsed_min = (time.time() - T_START) / 60
    if elapsed_min > GROUP_STOP_MIN:
        print(f'not starting group {{g}}: elapsed {{elapsed_min:.0f}} min > {{GROUP_STOP_MIN}}'); break
    for a in ORDER[g % 4:] + ORDER[:g % 4]:
        if a not in live: continue
        run_round(f'{{a}}_{{g}}', ids, ARM_DIRS[a])
        if g == 0 and not arm_gate(f'{{a}}_{{g}}', a):
            live.discard(a); print('ARM DROPPED (config gate):', a)
proxy.stop()
_done = [g for g in range(len(groups)) if all(f'{{a}}_{{g}}' in RESULTS and 'n' in RESULTS[f'{{a}}_{{g}}'] for a in live)]
print('\\n===== G27 PART', PART, 'SUMMARY (paired E4B config sweep on FreshSWE-Py) =====', '| complete groups', _done, '| hook', fresh_env.install_hook.stats)
_solved = {{}}
for a in ORDER:
    rs = [RESULTS[f'{{a}}_{{g}}'] for g in _done if f'{{a}}_{{g}}' in RESULTS]
    _solved[a] = sorted({{i for r in rs for i in r['resolved_ids']}})
    RESULTS[a + '_total'] = {{'n': sum(r['n'] for r in rs), 'resolved': sum(r['resolved'] for r in rs), 'patch_written': sum(r['patch_written'] for r in rs),
                            'time_cap_hit': sum(r['time_cap_hit'] for r in rs), 'mean_task_s': round(sum(r['mean_task_s'] * r['n'] for r in rs) / max(1, sum(r['n'] for r in rs)), 1),
                            'groups': len(rs), 'live': a in live}}
    print(a, RESULTS[a + '_total'])
_c = set(_solved['c4096'])
for a in ORDER[1:]:
    s = set(_solved[a]); RESULTS[a + '_vs_c4096'] = {{'only_arm': len(s - _c), 'only_control': len(_c - s), 'both': len(s & _c)}}
    print(a, 'vs c4096:', RESULTS[a + '_vs_c4096'])
RESULTS['finished'] = time.strftime('%Y-%m-%d %H:%M:%S'); save_results()
_wd.cancel()
'''

for part in ("a", "b"):
    nb = json.loads(SRC_NB)
    cells = nb["cells"]
    txt = {i: "".join(c["source"]) for i, c in enumerate(cells)}
    tag = f"g27{part}"

    s = txt[3]
    s = sub(s, "G2 = WORKING_DIR / 'g25b'", f"PART, PART_IDX = '{part}', {'ab'.index(part)}\nG2 = WORKING_DIR / '{tag}'")
    s = sub(s, "'g25b_summary.json'", f"'{tag}_summary.json'")
    s = sub(s, f"BUDGET_MIN = {BUDGET_MIN}", f"BUDGET_MIN = {BUDGET_MIN}")
    txt[3] = s

    s = txt[7]
    s = sub(s, "def run_round(tag, ids):\n", "def run_round(tag, ids, arm_dir=None):\n    arm_dir = arm_dir or ARM\n")
    s = sub(s, "submission_dir=ARM, models=models", "submission_dir=arm_dir, models=models")
    s = sub(s, "verbose=False, **budget_of(ARM))", "verbose=False, **budget_of(arm_dir))")
    a = s.index("# ------------------------------------------------------------------ G25b: passes")
    s = s[:a] + SWEEP.lstrip("\n")
    assert "G25b" not in s and "PASSES" not in s, "leftover G25b code"
    txt[7] = s

    txt[0] = (f"# G27{part.upper()}: paired E4B config sweep on FreshSWE-Py, part {part} (160 tasks x arms c4096 / t1024 / t512 / b5r)\n\n"
              f"Output: `{tag}/<arm>_<group>/`, `{tag}/{tag}_summary.json`, capture for the config gates.")
    for i, c in enumerate(cells):
        c["source"] = txt[i].splitlines(True)
        if c["cell_type"] == "code":
            compile(txt[i], f"cell{i}", "exec")
    out = ROOT / "kaggle_assets" / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = json.loads((ROOT / "kaggle_assets" / "g25b" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update({"id": f"noobhunterjay/gemma-4-{tag}-e4b-config-sweep", "title": f"Gemma 4 {tag.upper()} E4B Config Sweep", "code_file": f"{tag}.ipynb"})
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", out)
