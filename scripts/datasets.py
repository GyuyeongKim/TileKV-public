#!/usr/bin/env python3
"""Downloads the public datasets of the evaluation and prepares the workload files of a model.

    datasets.py [--data data] [--models models] [--model qwen3-8b-w8a8] [WORKLOAD ...]

WORKLOAD is any of loogle, warm, chat, agent, mooncake (default: all). The raw files go to DATA/raw and are downloaded
once:

    loogle, warm   LooGLE, the short-dependency questions on Wikipedia documents (bigai-nlco/LooGLE on Hugging Face)
    chat           ShareGPT (anon8231489123/ShareGPT_Vicuna_unfiltered on Hugging Face)
    agent          mini-SWE-agent v2 trajectories on SWE-bench Verified, the run 20260217_mini-v2.0.0_minimax-2-5-high
                   of the bash-only leaderboard (the public bucket swe-bench-submissions)
    mooncake       the conversation and tool-and-agent traces of Mooncake (kvcache-ai/Mooncake at commit 5a5761a0)

The workload files go to DATA/MODEL, because prompts are cut and counted with the tokenizer of the model
(scripts/workloads/*.py). scripts/run.sh draws the arrivals of each run, and the Mooncake requests of each rate. A file
whose hash is known from the runs behind the results in the README is compared with it.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
AGENT_BUCKET = 'https://swe-bench-submissions.s3.amazonaws.com'
AGENT_PREFIX = 'bash-only/20260217_mini-v2.0.0_minimax-2-5-high/trajs/'
MOONCAKE = ('https://raw.githubusercontent.com/kvcache-ai/Mooncake/5a5761a011d698bed92d25045e8d7e3c2aad1496/'
            'FAST25-release/traces/')
# sha256 of the workload files behind the results in the README, per tokenizer
KNOWN = {
    'qwen3': {
        'loogle_d105_t8000.txt': '30a77f24d2842cdb259a71c846f3b84c2679face31a9b022f4a8878961c7dd32',
        'loogle_d20_t4000.txt': 'c4984740922bf4d39a8dd2fdd628d79d798854692889dab6c5ac29b956bb55d9',
        'loogle_d20_t8000.txt': '766d340a24bf599b8874e88796213c6b308f706d5b5dbabddc3c1fd367dab1d5',
        'loogle_d20_t16000.txt': 'c8c2c782a9eb4fb870cd2899d4567da460351163ea9172f5081fc1c62195bd15',
        'sharegpt.txt': 'c3bc7aee0ee9303a6aa1f7f018240a855aa7e02ddffe7acd373a8f83c2ed5444',
        'agent.txt': '5430f5d444bd013577058f8c90d545f4a33ddd803bdf03d6ebcfe76818d6460f',
    },
    'llama3.1': {
        'loogle_d105_t8000.txt': 'ca00d52338e8f6ffae85ec87b3bf892c44205e15688fec688eaefe0f6c6f32f8',
        'loogle_d20_t8000.txt': '3b669d77c9e91776961848d866872f95ac6a93a1490d89e966f28883248a82f6',
        'agent.txt': 'e8d436616040df8a148c4a7d39c33f75a59d40c4234c7ca0d140add65e5a0172',
    },
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, path):
    if os.path.exists(path):
        return
    print(f'downloading {url}', flush=True)
    tmp = path + '.part'
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'tilekv-datasets'})) as r, \
            open(tmp, 'wb') as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)


def hub(repo, name, path):
    if os.path.exists(path):
        return
    from huggingface_hub import hf_hub_download
    print(f'downloading {name} of {repo}', flush=True)
    got = hf_hub_download(repo, name, repo_type='dataset', local_dir=os.path.dirname(path) + '/.hub')
    os.replace(got, path)


def agent_trajectories(raw):
    d = os.path.join(raw, 'agent_trajs')
    if os.path.exists(os.path.join(d, 'complete')):
        return d
    os.makedirs(d, exist_ok=True)
    ns, keys, token = '{http://s3.amazonaws.com/doc/2006-03-01/}', [], None
    while True:   # the listing comes in pages of 1,000 keys
        q = {'list-type': '2', 'prefix': AGENT_PREFIX}
        if token:
            q['continuation-token'] = token
        with urllib.request.urlopen(f'{AGENT_BUCKET}/?{urllib.parse.urlencode(q)}') as r:
            page = ET.fromstring(r.read())
        keys += [c.find(ns + 'Key').text for c in page.findall(ns + 'Contents')]
        token = page.findtext(ns + 'NextContinuationToken')
        if not token:
            break
    keys = [k for k in keys if k.endswith('.traj.json')]
    print(f'{len(keys)} trajectories', flush=True)
    for k in keys:
        fetch(f'{AGENT_BUCKET}/{urllib.parse.quote(k)}', os.path.join(d, os.path.basename(k)))
    open(os.path.join(d, 'complete'), 'w').close()
    return d


def prepare(script, out, *args):
    if os.path.exists(out):
        return
    cmd = [sys.executable, os.path.join(HERE, 'workloads', script), *args]
    print(' '.join(cmd), flush=True)
    tmp = out + '.part'
    cmd[cmd.index(out)] = tmp
    subprocess.run(cmd, check=True)
    for suffix in ('.docs', '.warm', '.warm_arr', '.stats'):
        if os.path.exists(tmp + suffix):
            os.replace(tmp + suffix, out + suffix)
    os.replace(tmp, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', default='data')
    ap.add_argument('--models', default='models')
    ap.add_argument('--model', default='qwen3-8b-w8a8')
    ap.add_argument('workloads', nargs='*', default=['loogle', 'warm', 'chat', 'agent', 'mooncake'])
    a = ap.parse_args()
    raw, out, model = os.path.join(a.data, 'raw'), os.path.join(a.data, a.model), os.path.join(a.models, a.model)
    os.makedirs(raw, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(os.path.join(model, 'tokenizer_config.json')):
        sys.exit(f'no model in {model} (scripts/models.py)')
    made = []
    for w in a.workloads:
        if w in ('loogle', 'warm'):
            src = os.path.join(raw, 'shortdep_qa.jsonl')
            hub('bigai-nlco/LooGLE', 'data/shortdep_qa.jsonl', src)
            for docs, tokens in ([(105, 8000)] if w == 'loogle' else [(20, 4000), (20, 8000), (20, 16000)]):
                made.append(f'loogle_d{docs}_t{tokens}.txt')
                prepare('loogle.py', os.path.join(out, made[-1]), src, model, os.path.join(out, made[-1]), str(docs),
                        str(tokens))
        elif w == 'chat':
            src = os.path.join(raw, 'ShareGPT_V3_unfiltered_cleaned_split.json')
            hub('anon8231489123/ShareGPT_Vicuna_unfiltered', 'ShareGPT_V3_unfiltered_cleaned_split.json', src)
            made.append('sharegpt.txt')
            prepare('sharegpt.py', os.path.join(out, made[-1]), src, model, os.path.join(out, made[-1]), '--maxctx',
                    '16384', '--outcap', '1024')
        elif w == 'agent':
            made.append('agent.txt')
            prepare('agent.py', os.path.join(out, made[-1]), agent_trajectories(raw), model,
                    os.path.join(out, made[-1]), '--maxctx', '32768')
        elif w == 'mooncake':
            for name in ('conversation_trace.jsonl', 'toolagent_trace.jsonl'):
                fetch(MOONCAKE + name, os.path.join(raw, name))
        else:
            sys.exit(f'unknown workload {w}')
    known = KNOWN.get('qwen3' if a.model.startswith('qwen3') else a.model.split('-')[0], {})
    for name in made:
        h = sha256(os.path.join(out, name))
        note = '' if name not in known else ('  the file of the results' if h == known[name] else
                                             '  DIFFERS from the file of the results (another dataset or tokenizer '
                                             'version)')
        print(f'{h}  {os.path.join(out, name)}{note}')


if __name__ == '__main__':
    main()
