#!/usr/bin/env python3
"""mini-SWE-agent v2 trajectories on SWE-bench Verified as agent sessions for scripts/loadgen.c (session type R).

One trajectory = one session. The prompt of call k is [system, task, A_1, T_1, ..., A_(k-1), T_(k-1)] and its recorded
output is A_k (the assistant message with its bash tool call). Per call the file carries:
  max_tokens  the tokens of A_k as the model's chat template renders it (content and tool call block, up to and
              including the end-of-turn marker), at least 1
  gap_s       the recorded tool time before call k: T_(k-1).extra.timestamp - A_(k-1).extra.timestamp (0 for k = 1)
  fragment    JSON array of the messages appended before call k after the previous output: [system, task] for k = 1,
              [T_(k-1)] (plus a user format-error message if the trajectory has one) after
  recorded    JSON object A_k (role, content, tool_calls with id, type, function{name, arguments as a JSON string})
reasoning, reasoning_details, extra and refusal are dropped (the history that an agent resends holds no reasoning).
Token counts: the whole conversation is rendered once with the model's chat template (tools = mini-swe-agent's bash
schema, enable_thinking False) and tokenized once with offsets. The prompt length of call k is the tokens of the
rendered text up to the start of A_k's turn plus the tokens of the generation prompt. --check N verifies this against
apply_chat_template(prompt_k, add_generation_prompt=True) for the first N tasks and prints the largest difference.
Context cut: a session ends before its first call whose prompt length + max_tokens passes --maxctx (default 32768).
Sessions with fewer than --mincalls (default 2) calls are dropped. Sessions are shuffled with --seed (default 1).
Output: OUT (the sessions file), OUT.stats (per session: instance, calls kept, calls in the trajectory, first and
last prompt tokens).
usage: agent.py TRAJ_DIR TOKENIZER_DIR OUT [--maxctx 32768] [--mincalls 2] [--seed 1] [--check 3] [--limit N]"""
import bisect
import glob
import json
import os
import random
import sys

from transformers import AutoTokenizer

BASH_TOOL = {'type': 'function', 'function': {'name': 'bash', 'description': 'Execute a bash command',
             'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command']}}}


def arg(k, d):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d


src, tokdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
maxctx, mincalls, seed = int(arg('--maxctx', 32768)), int(arg('--mincalls', 2)), int(arg('--seed', 1))
ncheck, limit = int(arg('--check', 3)), int(arg('--limit', 0))
tok = AutoTokenizer.from_pretrained(tokdir)
KW = dict(tools=[BASH_TOOL], enable_thinking=False)


def reduce(m):
    r = {'role': m['role'], 'content': m.get('content') or ''}
    if m['role'] == 'assistant' and m.get('tool_calls'):
        r['tool_calls'] = [{'id': c['id'], 'type': 'function',
                            'function': {'name': c['function']['name'], 'arguments': c['function']['arguments']}}
                           for c in m['tool_calls']]
    if m['role'] == 'tool':
        r['tool_call_id'] = m['tool_call_id']
    return r


def for_template(m):   # the template wants the arguments as a mapping (vLLM parses the JSON string the same way)
    if 'tool_calls' not in m:
        return m
    t = dict(m)
    t['tool_calls'] = [{**c, 'function': {**c['function'], 'arguments': json.loads(c['function']['arguments'])}}
                       for c in m['tool_calls']]
    return t


gen = tok.apply_chat_template([{'role': 'user', 'content': 'x'}], add_generation_prompt=True, tokenize=False, **KW)
if '<|im_start|>' in gen:   # Qwen's template (the markers this script was written and checked with)
    HDR, END = '<|im_start|>assistant\n', '<|im_end|>'
    gen = gen[gen.rindex('<|im_start|>assistant'):]
else:                       # Llama 3.x's template (assistant turn = header ... <|eot_id|>); checked by --check
    HDR, END = '<|start_header_id|>assistant<|end_header_id|>\n\n', '<|eot_id|>'
    base = tok.apply_chat_template([{'role': 'user', 'content': 'x'}], add_generation_prompt=False, tokenize=False, **KW)
    gen = gen[len(base):]
ngen = len(tok(gen, add_special_tokens=False)['input_ids'])
files = sorted(glob.glob(os.path.join(src, '*.traj.json')))
if limit:
    files = files[:limit]
sessions, stats, worst, checked, total_calls, skipped = [], [], 0, 0, 0, []
for f in files:
    d = json.load(open(f))
    M = [m for m in d['messages'] if m['role'] != 'exit']
    R = [reduce(m) for m in M]
    T = [for_template(m) for m in R]
    try:
        text = tok.apply_chat_template(T, tokenize=False, **KW)
    except Exception as e:   # e.g. Llama 3.1's template refuses an assistant message with several tool calls
        skipped.append((os.path.basename(f), str(e)[:80]))
        continue
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    starts = [s for s, _ in enc['offset_mapping']]
    # the start of every message's turn in the rendered text, found in order (the template renders one turn per
    # message, and consecutive tool messages share one user turn in Qwen3's template, so search per assistant)
    pos, calls = 0, []
    ia = [i for i, m in enumerate(R) if m['role'] == 'assistant']
    total_calls += len(ia)
    for i in ia:
        a0 = text.index(HDR, pos)
        a1 = text.index(END, a0) + len(END)
        pos = a1
        before = bisect.bisect_left(starts, a0)
        hdr = bisect.bisect_left(starts, a0 + len(HDR))
        end = bisect.bisect_left(starts, a1)
        calls.append((i, before + ngen, max(1, end - hdr)))
    if checked < ncheck:
        for i, plen, _ in calls[:: max(1, len(calls) // 6)]:
            exact = len(tok(tok.apply_chat_template(T[:i], add_generation_prompt=True, tokenize=False, **KW), add_special_tokens=False)['input_ids'])
            worst = max(worst, abs(exact - plen))
        checked += 1
    kept, prev = [], None
    for n, (i, plen, mt) in enumerate(calls):
        if plen + mt > maxctx:
            break
        if n == 0:
            frag, gap = R[:i], 0.0
        else:
            pi = calls[n - 1][0]
            frag = R[pi + 1:i]
            ta = M[pi].get('extra', {}).get('timestamp')
            tt = [m.get('extra', {}).get('timestamp') for m in M[pi + 1:i] if m['role'] == 'tool']
            gap = max(0.0, tt[-1] - ta) if ta is not None and tt and tt[-1] is not None else 0.0
        kept.append((mt, gap, frag, R[i], plen))
    if len(kept) >= mincalls:
        sessions.append((d.get('instance_id', os.path.basename(f)), kept))
    stats.append((d.get('instance_id', os.path.basename(f)), len(kept), len(calls), kept[0][4] if kept else 0,
                  kept[-1][4] if kept else 0))
random.Random(seed).shuffle(sessions)
with open(out, 'w') as fo:
    for _, kept in sessions:
        fo.write(f'R {len(kept)}\n')
        for mt, gap, frag, rec, _ in kept:
            fo.write(f'{mt}\t{gap:.3f}\t{json.dumps(frag)}\t{json.dumps(rec)}\n')
with open(out + '.stats', 'w') as fo:
    fo.write('# instance calls_kept calls_total first_prompt_tokens last_prompt_tokens\n')
    for s in stats:
        fo.write(' '.join(str(x) for x in s) + '\n')
nk = sum(len(k) for _, k in sessions)
pl = sorted(p for _, k in sessions for *_, p in k)
mts = sorted(c[0] for _, k in sessions for c in k)
print(f'{len(sessions)} sessions of {len(files)} trajectories, {nk} of {total_calls} calls kept ({nk / max(1, total_calls):.1%}) '
      f'at maxctx {maxctx}; prompt tokens median {pl[len(pl) // 2]} p90 {pl[int(len(pl) * 0.9)]}; max_tokens median '
      f'{mts[len(mts) // 2]} p90 {mts[int(len(mts) * 0.9)]}; token-count check on {checked} tasks: largest difference {worst}; '
      f'{len(skipped)} tasks skipped (template error){": " + str(skipped[:3]) if skipped else ""}')
