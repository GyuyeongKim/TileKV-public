"""Builds the attention kernels as PyTorch extensions.

    python -m tilekv.build [DIR]

The kernels use AMX and AVX-512, so they are compiled on the machine that runs them (`-march=sapphirerapids`), against
the PyTorch of the current environment. The build needs g++, the Python headers, and ninja (a dependency of this
package). `tilekv serve` builds the kernels on first use. Each kernel gets its own directory under DIR. The default DIR
is named after the sources, the compiler flags and the PyTorch version, so a build is reused until one of them
changes.
"""
import fcntl
import hashlib
import os
import sys

KERNELS = {
    'tilekv_hit_bf16': 'hit_attention_bf16.cpp',
    'tilekv_native_kv': 'native_kv.cpp',
    'tilekv_hit_int8': 'hit_attention_int8.cpp',
}
CFLAGS = ['-O3', '-march=sapphirerapids', '-fopenmp']
LDFLAGS = ['-fopenmp']


def source_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.path.join(here, 'src'), os.path.join(here, '..', 'src')):
        if os.path.isfile(os.path.join(d, 'native_kv.cpp')):
            return os.path.abspath(d)
    raise FileNotFoundError('the kernel sources (*.cpp) are not with the tilekv package')


def default_dir():
    import torch
    h = hashlib.sha256((torch.__version__ + ' '.join(CFLAGS + LDFLAGS)).encode())
    for f in sorted(KERNELS.values()):
        h.update(open(os.path.join(source_dir(), f), 'rb').read())
    cache = os.environ.get('XDG_CACHE_HOME', os.path.join(os.path.expanduser('~'), '.cache'))
    return os.path.join(cache, 'tilekv', h.hexdigest()[:16])


def kernel_dir(path, name):
    return os.path.join(path, name)


def build(path=None, verbose=False):
    """Builds the kernels into `path` and returns it."""
    if 'amx_tile' not in open('/proc/cpuinfo').read():
        raise RuntimeError('this CPU has no AMX (no amx_tile flag in /proc/cpuinfo)')
    # ninja is installed next to the interpreter, which is not on PATH when the environment is not activated
    os.environ['PATH'] = os.path.dirname(os.path.abspath(sys.executable)) + os.pathsep + os.environ.get('PATH', '')
    from torch.utils.cpp_extension import load
    path = os.path.abspath(path or default_dir())
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, 'build.lock'), 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)   # one build at a time; released when this process ends, however it ends
        for name, source in KERNELS.items():
            d = kernel_dir(path, name)
            os.makedirs(d, exist_ok=True)
            # PyTorch guards a build with a lock file, and a build that was killed leaves it behind. No other build
            # runs while we hold build.lock, so a lock file found here is stale.
            stale = os.path.join(d, 'lock')
            if os.path.exists(stale):
                os.remove(stale)
            load(name=name, sources=[os.path.join(source_dir(), source)], extra_cflags=CFLAGS, extra_ldflags=LDFLAGS,
                 build_directory=d, verbose=verbose)   # ninja compiles only what changed
    return path


if __name__ == '__main__':
    print(build(sys.argv[1] if len(sys.argv) > 1 else None, verbose=True))
