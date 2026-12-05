#!/usr/bin/env python3
"""Draws SLO attainment over load, one panel per workload and one line per system.

    plot.py SUMMARY.csv OUT.svg [MODEL] [SYSTEM ...]

SUMMARY.csv is RESULTS/summary.csv of scripts/score.py, or assets/results.csv (the measurements behind the README), with the
columns model, workload, system, load, attainment. A load with several seeds is drawn at their mean. MODEL selects one
model (default qwen3-8b-w8a8), and SYSTEM the systems to draw (default: all in the file).
"""
import collections
import csv
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import matplotlib.ticker   # noqa: E402

SYSTEMS = [   # name, label, color, marker, line style
    ('tilekv', 'TileKV', '#D85A4D', '^', '-'),
    ('vllm', 'vLLM (BF16)', '#3D6FA0', 'o', '-'),
    ('vllm-fp8', 'vLLM (FP8)', '#81A1C1', 'D', '-.'),
    ('sarathi', 'Sarathi-Serve', '#6E6E6E', 's', '--'),
    ('sglang', 'SGLang', '#D9A65A', 'd', '-'),
    ('slos-serve', 'SLOs-Serve', '#8E72B5', 'v', '-'),
    ('pd', 'P/D disaggregation', '#4A9D7A', 'P', '-'),
    ('tilekv-shared-reads', 'Shared reads only', '#E8A29A', '<', '-'),
    ('tilekv-native-kv', 'TileKV without step formation', '#B8473C', '>', '-'),
]
WORKLOADS = [('loogle', 'LooGLE'), ('warm-4k', 'Warm 4K'), ('warm-8k', 'Warm 8K'), ('warm-16k', 'Warm 16K'),
             ('chat', 'Chat'), ('agent', 'Agent'), ('mooncake-tool', 'Tool & agent'), ('mooncake-conv', 'Conversation')]


def main():
    src, out = sys.argv[1], sys.argv[2]
    model = sys.argv[3] if len(sys.argv) > 3 else 'qwen3-8b-w8a8'
    only = set(sys.argv[4:])
    pts = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader(open(src)):
        if r['model'] == model and (not only or r['system'] in only):
            pts[(r['workload'], r['system'])][float(r['load'])].append(float(r['attainment']))
    panels = [(w, title) for w, title in WORKLOADS if any(k[0] == w for k in pts)]
    if not panels:
        sys.exit(f'no rows of {model} in {src}')
    cols = min(4, len(panels))
    rows = (len(panels) + cols - 1) // cols
    plt.rcParams.update({'font.family': ['Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 11})
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.7 * rows + 0.6), squeeze=False)
    shown = {}
    for ax, (w, title) in zip(axes.flat, panels):
        for name, label, color, marker, style in SYSTEMS:
            c = pts.get((w, name))
            if not c:
                continue
            xs = sorted(c)
            line, = ax.plot(xs, [100 * sum(c[x]) / len(c[x]) for x in xs], color=color, marker=marker, markersize=6,
                            linewidth=1.8, linestyle=style, label=label)
            shown.setdefault(label, line)
        ax.axhline(90, color='#999999', linewidth=0.8, linestyle='--')
        ax.set_xscale('log')
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(0, 103)
        ax.set_title(title, fontsize=11)
        ax.grid(True, alpha=0.3, linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for r in range(rows):
        axes[r][0].set_ylabel('SLO Attainment (%)')
    for ax in axes[-1]:
        ax.set_xlabel('Load (Requests/s)')
    fig.legend(shown.values(), shown.keys(), loc='upper center', ncol=min(len(shown), 7), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (2.7 * rows + 0.6)))
    fig.savefig(out)


if __name__ == '__main__':
    main()
