#!/usr/bin/env python3
"""Fetches the models of the evaluation into MODELS/NAME, each at a fixed revision. All have INT8 weights and activations
(W8A8), which vLLM's CPU backend runs on AMX.

    models.py [--models models] [--verify] NAME [NAME ...]

    qwen3-8b-w8a8        gyuyeongkim/Qwen3-8B-quantized.w8a8: Qwen/Qwen3-8B (revision b968826d9c46) quantized with
                         scripts/quantize.py, which follows the recipe that Red Hat published for its W8A8
                         checkpoints
    llama3.1-8b-w8a8     RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8
    qwen3-30b-a3b-w8a8   RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w8a8

scripts/models.sha256 lists the hash of every file of the three models as the experiments used them. A model is
compared with the list after it is fetched, and --verify compares a model that is already there.
"""
import argparse
import hashlib
import os
import sys

PUBLISHED = {
    'qwen3-8b-w8a8': ('gyuyeongkim/Qwen3-8B-quantized.w8a8', '880added99fb9221da66c2b42b4ee4141f4963d7'),
    'llama3.1-8b-w8a8': ('RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8',
                         '024e24cbe4153670f747383ea3265d0fb197c727'),
    'qwen3-30b-a3b-w8a8': ('RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w8a8',
                           'b2b37fb1c4cd5a5769b841ef1f672627b8304d8e'),
}
HERE = os.path.dirname(os.path.abspath(__file__))


def verify(models, name):
    """Compares the files of a model with scripts/models.sha256 and returns the names that differ or are missing."""
    bad = []
    for line in open(os.path.join(HERE, 'models.sha256')):
        want, path = line.split()
        if not path.startswith(name + '/'):
            continue
        full = os.path.join(models, path)
        if not os.path.isfile(full):
            bad.append(path + ' (missing)')
            continue
        h = hashlib.sha256()
        with open(full, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 22), b''):
                h.update(chunk)
        if h.hexdigest() != want:
            bad.append(path)
    print(f'{os.path.join(models, name)}: ' + ('the files of the experiments' if not bad else 'differs in ' + ', '.join(bad)))
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--models', default='models')
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('names', nargs='+', choices=sorted(PUBLISHED))
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    failed = False
    for name in a.names:
        out = os.path.join(a.models, name)
        mark = os.path.join(out, '.incomplete')   # present from the start of a download to its end
        if os.path.exists(os.path.join(out, 'config.json')) and not os.path.exists(mark):
            print(f'{out} exists')
            if a.verify and verify(a.models, name):
                failed = True
            continue
        os.makedirs(out, exist_ok=True)
        open(mark, 'w').close()
        repo, revision = PUBLISHED[name]
        snapshot_download(repo, revision=revision, local_dir=out)
        os.remove(mark)
        if verify(a.models, name):
            failed = True
        else:
            print(f'{out} ready')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
