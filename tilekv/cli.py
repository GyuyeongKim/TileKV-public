"""Command line of TileKV.

    tilekv serve MODEL [TileKV options] [vllm serve options]
    tilekv build [DIR]

`tilekv serve` starts `vllm serve` with TileKV attached: engine-native KV, shared-read hit attention and context-aware
step formation. MODEL comes first. Options that `tilekv serve` does not know go to `vllm serve` unchanged.

    --kv int8|bf16           KV format: engine-native INT8 (default) or vLLM's 16-bit KV
    --no-shared-reads        with --kv bf16: keep vLLM's attention kernel for hit requests
    --no-step-formation      keep vLLM's scheduler
    --cost-model FILE        cost model of this CPU and model for step formation: a file written by
                             scripts/calibrate.sh, or the name of one under tilekv/cost as CPU/MODEL
    --tpot-ms MS             TPOT SLO that step formation keeps (default 100)
    --ttft-mult X            TTFT SLO: max(floor, X times the unloaded prefill time) (default 3)
    --ttft-floor-s S         (default 0.5)
    --sched-trace FILE       write one record per step (tilekv/scheduler.py)
"""
import argparse
import importlib.util
import os
import sys

from tilekv import build as kernels

COST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cost')


def cost_model(name, kernel):
    """Path of a cost model given as a file, or as CPU/MODEL among the included ones for the attention kernel in use
    (int8, bf16, or vllm for vLLM's own kernel)."""
    if os.path.isfile(name):
        return os.path.abspath(name)
    path = os.path.join(COST_DIR, f'{name}.{kernel}.json')
    if os.path.isfile(path):
        return path
    suffix = f'.{kernel}.json'
    have = sorted(os.path.join(os.path.basename(d), f[:-len(suffix)]) for d, _, fs in os.walk(COST_DIR)
                  for f in fs if f.endswith(suffix))
    sys.exit(f'no cost model {name!r} for the {kernel} kernel; included: {", ".join(have) or "none"}')


def preload():
    """LD_PRELOAD with the allocator and the OpenMP runtime that vLLM's CPU backend runs with. The kernels are built
    with -fopenmp, and with Intel's runtime preloaded they run on vLLM's own thread team."""
    libs = [p for p in os.environ.get('LD_PRELOAD', '').split(':') if p]
    site = os.path.dirname(os.path.dirname(importlib.util.find_spec('vllm').origin))
    for name, places in (('libtcmalloc_minimal.so.4', ['vllm/libs']), ('libiomp5.so', ['../../', 'vllm/libs'])):
        if any(name in p for p in libs):
            continue
        found = [p for p in (os.path.normpath(os.path.join(site, place, name)) for place in places) if os.path.isfile(p)]
        if found:
            libs.append(found[0])
        else:
            print(f'tilekv: {name} is not in this environment and is not preloaded', file=sys.stderr)
    return ':'.join(libs)


def serve(argv):
    if not argv or argv[0].startswith('-'):
        sys.exit('usage: tilekv serve MODEL [TileKV options] [vllm serve options]')
    ap = argparse.ArgumentParser(prog='tilekv serve', add_help=False, allow_abbrev=False)
    ap.add_argument('--kv', choices=('int8', 'bf16'), default='int8')
    ap.add_argument('--no-shared-reads', action='store_true')
    ap.add_argument('--no-step-formation', action='store_true')
    ap.add_argument('--cost-model')
    ap.add_argument('--tpot-ms', type=float, default=100.0)
    ap.add_argument('--ttft-mult', type=float, default=3.0)
    ap.add_argument('--ttft-floor-s', type=float, default=0.5)
    ap.add_argument('--sched-trace')
    model = argv[0]
    args, rest = ap.parse_known_args(argv[1:])
    if args.no_shared_reads and args.kv == 'int8':
        sys.exit('--no-shared-reads needs --kv bf16: engine-native KV is read by the shared-read kernel')
    if any(a.split('=')[0] in ('--kv-cache-dtype', '--scheduler-cls') for a in rest):
        sys.exit('--kv-cache-dtype and --scheduler-cls are set by tilekv serve (--kv, --no-step-formation)')
    cost = None
    if not args.no_step_formation:
        if not args.cost_model:
            sys.exit('step formation needs --cost-model (or --no-step-formation)')
        cost = cost_model(args.cost_model, 'vllm' if args.no_shared_reads else args.kv)
    env = dict(os.environ)
    env['TILEKV_KERNELS'] = kernels.build(os.environ.get('TILEKV_KERNELS'))
    env['TILEKV_KV'] = args.kv
    env['TILEKV_SHARED_READS'] = '0' if args.no_shared_reads else '1'
    site = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_site')
    env['PYTHONPATH'] = site + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env['LD_PRELOAD'] = preload()
    cmd = ['vllm', 'serve', model]
    if args.kv == 'int8':
        cmd += ['--kv-cache-dtype', 'int8_per_token_head']
    if cost:
        env['TILEKV_COST_MODEL'] = cost
        env['TILEKV_TPOT_MS'], env['TILEKV_TTFT_MULT'] = str(args.tpot_ms), str(args.ttft_mult)
        env['TILEKV_TTFT_FLOOR_S'] = str(args.ttft_floor_s)
        if args.sched_trace:
            env['TILEKV_SCHED_TRACE'] = os.path.abspath(args.sched_trace)
        cmd += ['--scheduler-cls', 'tilekv.scheduler.StepFormationScheduler']
    vllm = os.path.join(os.path.dirname(sys.executable), 'vllm')
    if os.path.isfile(vllm):
        os.execve(vllm, cmd + rest, env)
    os.execvpe('vllm', cmd + rest, env)


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == 'serve' and len(sys.argv) >= 3 and sys.argv[2] not in ('-h', '--help'):
        serve(sys.argv[2:])
    elif len(sys.argv) >= 2 and sys.argv[1] == 'build':
        print(kernels.build(sys.argv[2] if len(sys.argv) > 2 else None, verbose=True))
    else:
        print(__doc__.strip())
        sys.exit(0 if len(sys.argv) >= 2 and sys.argv[-1] in ('-h', '--help') else 2)
