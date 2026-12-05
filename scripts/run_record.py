#!/usr/bin/env python3
"""Writes run.json into a run directory: the settings that scripts/run.sh passes in the environment, the machine, the
versions of the serving packages in the environment of the server, and the hashes of the inputs, so that a run
describes itself.
usage: run_record.py RUN_DIR MODEL_DIR   (called by scripts/run.sh)"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

run, model_dir = sys.argv[1], sys.argv[2]
env = os.environ


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path, default=''):
    try:
        return open(path).read().strip()
    except OSError:
        return default


def out(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ''


def versions(python):
    """Versions of the serving packages installed for the interpreter `python`."""
    code = ('import json, importlib.metadata as m\n'
            'v = {}\n'
            'for n in ("vllm", "sglang", "torch", "transformers", "tilekv"):\n'
            '    try:\n'
            '        v[n] = m.version(n)\n'
            '    except m.PackageNotFoundError:\n'
            '        pass\n'
            'print(json.dumps(v))')
    try:
        return json.loads(out(python, '-c', code))
    except ValueError:
        return {}


cpu = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), '')
mem_kb = int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemTotal')))
inputs = {os.path.basename(p): sha256(p) for p in (env['SESS'], env['ARR']) if os.path.isfile(p)}
record = {
    'system': env['SYSTEM'], 'workload': env['WORKLOAD'], 'rate': float(env['RATE']), 'seed': int(env['SEED']),
    'model': env['MODEL'], 'kv_gib': env['KV'], 'cost_cpu': env['CPU'],
    'model_cpus': env['MODEL_CPUS'], 'front_cpus': env['FRONT_CPUS'], 'client_cpus': env['CLIENT_CPUS'],
    'drain_cap_s': float(env['DRAIN_CAP']) if env.get('DRAIN_CAP') else None,
    'server_args': env.get('SERVER_ARGS', ''), 'prefix_cache': env.get('PREFIX_CACHE', '1') != '0',
    'step_log': bool(env.get('STEP_LOG')), 'profile': bool(env.get('PROFILE')),
    'client_status': int(env['RC']),
    'start': time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(int(env['START']))),
    'end': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    'host': platform.node(), 'cpu': cpu, 'cpus_online': read('/sys/devices/system/cpu/online'),
    'smt': read('/sys/devices/system/cpu/smt/control'),
    'governor': read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'),
    'memory_gb': round(mem_kb / 1e6, 1), 'kernel': platform.release(),
    'python': platform.python_version(), 'server_python': env['SERVER_PYTHON'], 'server_versions': versions(env['SERVER_PYTHON']),
    'tilekv_commit': out('git', 'rev-parse', 'HEAD'),
    'tilekv_modified': bool(out('git', 'status', '--porcelain', '--untracked-files=no')),
    'model_config_sha256': sha256(os.path.join(model_dir, 'config.json')),
    'inputs_sha256': inputs,
}
with open(os.path.join(run, 'run.json'), 'w') as f:
    json.dump(record, f, indent=1)
    f.write('\n')
