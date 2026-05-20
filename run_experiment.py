#!/usr/bin/env python3
"""
0A-008: Experiment Orchestration & Entry Point
Unified CLI to reproduce any 0A-phase experiment.

Usage:
    python run_experiment.py 0A-001
    python run_experiment.py 0A-002
    python run_experiment.py 0A-003
    python run_experiment.py 0A-004
    python run_experiment.py 0A-006
    python run_experiment.py 0A-007
    python run_experiment.py 0A-009
    python run_experiment.py 0A-all
"""

import os
import sys
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))


def run(cmd, label):
    print(f'\n{"="*60}')
    print(f'[{label}] Running: {cmd}')
    print('=' * 60)
    result = subprocess.run(cmd, shell=True, cwd=ROOT)
    if result.returncode != 0:
        print(f'[WARN] {label} exited with code {result.returncode}')
    return result.returncode


EXPERIMENTS = {
    '0A-001': {
        'description': 'Data & Encoding Audit',
        'cmd': lambda: 'python tools/audit_corpus.py --pattern "data/hc3_*.md"',
    },
    '0A-002': {
        'description': 'Local Window & Multiscale Entropy',
        'cmd': lambda: (
            'python tools/local_entropy.py --mode local --window-size 300 --stride 150 && '
            'python tools/local_entropy.py --mode multiscale --window-sizes 300 600 1200'
        ),
    },
    '0A-003': {
        'description': 'Entropy Curve Similarity',
        'cmd': lambda: 'python tools/curve_similarity.py --input results/0A-002-local-entropy.csv',
    },
    '0A-004': {
        'description': 'Compression Baselines',
        'cmd': lambda: 'python tools/compression_baselines.py --pattern "data/hc3_*.md"',
    },
    '0A-006': {
        'description': 'AI Index Minimal Baseline',
        'cmd': lambda: 'python tools/ai_baseline.py --pattern "data/hc3_*.md"',
    },
    '0A-007': {
        'description': 'Style Change Probe',
        'cmd': lambda: 'python tools/style_change_probe.py --pattern "data/hc3_*.md"',
    },
    '0A-009': {
        'description': 'Human/AI Standard Reference Profiles',
        'cmd': lambda: 'python tools/reference_profiles.py --pattern "data/hc3_*.md"',
    },
}

HITL_EXPERIMENTS = {
    '0A-005': {
        'description': 'Writer Fingerprint (needs metadata/corpus_manifest.csv)',
        'cmd': lambda: 'echo "0A-005 requires metadata/corpus_manifest.csv with author_id"',
    },
}

ALL_EXPERIMENTS = {**EXPERIMENTS, **HITL_EXPERIMENTS}


def print_index():
    print(f'\n{"=" * 60}')
    print('0A-Phase Experiment Index')
    print('=' * 60)
    print(f'  {"ID":10s} {"Status":10s}  Title')
    print(f'  {"-"*10} {"-"*10}  {"-"*40}')
    for eid in sorted(ALL_EXPERIMENTS.keys()):
        exp = ALL_EXPERIMENTS[eid]
        status = 'auto' if eid in EXPERIMENTS else 'hitl '
        print(f'  {eid:10s} {status:10s}  {exp["description"]}')
    print(f'\n  Usage: python run_experiment.py [ID]')
    print(f'         python run_experiment.py 0A-all')
    print(f'         python run_experiment.py index')
    print()


def main():
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'reports'), exist_ok=True)
    if len(sys.argv) < 2:
        print_index()
        return
    arg = sys.argv[1]
    if arg == 'index':
        print_index()
        return
    if arg == '0A-all':
        for eid in sorted(EXPERIMENTS.keys()):
            exp = EXPERIMENTS[eid]
            run(exp['cmd'](), f'{eid} {exp["description"]}')
        print('\nAll 0A auto experiments completed.')
        return
    if arg in ALL_EXPERIMENTS:
        exp = ALL_EXPERIMENTS[arg]
        run(exp['cmd'](), f'{arg} {exp["description"]}')
        return
    print(f'Unknown experiment: {arg}')
    print_index()


if __name__ == '__main__':
    main()
