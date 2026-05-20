#!/usr/bin/env python3
"""
Build labeled corpus from HC3-Chinese dataset.
Extracts human_answers (real) and chatgpt_answers (aigc) as separate Markdown files,
with length-matched sampling to control for text length confound.

Output: hc3_*.md files in the project root (replacing old test_doc files).
"""

import os
import json
import random
import re

random.seed(42)


def clean_text(text):
    """Normalize whitespace and strip."""
    if not text:
        return ''
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def build_corpus(jsonl_path='data/HC3-Chinese-all.jsonl',
                 output_dir='.',
                 n_per_label=20,
                 min_chars=300,
                 max_chars=5000):
    """Sample HC3 data and write labeled files."""

    with open(jsonl_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Collect all answers with their metadata
    human_items = []   # (text, source_question, domain)
    chatgpt_items = []

    for l in lines:
        d = json.loads(l)
        for ans in d.get('human_answers') or []:
            if ans and isinstance(ans, str) and len(ans) >= min_chars and len(ans) <= max_chars:
                human_items.append((clean_text(ans), d['question']))
        for ans in d.get('chatgpt_answers') or []:
            if ans and isinstance(ans, str) and len(ans) >= min_chars and len(ans) <= max_chars:
                chatgpt_items.append((clean_text(ans), d['question']))

    print(f'Collected: {len(human_items)} human items, {len(chatgpt_items)} ChatGPT items (>{min_chars} chars)')

    # Sample
    random.shuffle(human_items)
    random.shuffle(chatgpt_items)

    selected_human = human_items[:n_per_label]
    selected_chatgpt = chatgpt_items[:n_per_label]

    # Write files
    written = []
    for i, (text, question) in enumerate(selected_human):
        fname = f'hc3_human_{i+1:02d}.md'
        path = os.path.join(output_dir, fname)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(f'# HC3 Human Answer {i+1}\n\n')
            f.write(f'> 来源问题: {question}\n\n')
            f.write(text)
            f.write('\n')
        written.append((fname, 'human', len(text)))

    for i, (text, question) in enumerate(selected_chatgpt):
        fname = f'hc3_chatgpt_{i+1:02d}.md'
        path = os.path.join(output_dir, fname)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(f'# HC3 ChatGPT Answer {i+1}\n\n')
            f.write(f'> 来源问题: {question}\n\n')
            f.write(text)
            f.write('\n')
        written.append((fname, 'chatgpt', len(text)))

    # summary
    print(f'\nWritten {len(written)} files:')
    human_lens = [w[2] for w in written if w[1] == 'human']
    chatgpt_lens = [w[2] for w in written if w[1] == 'chatgpt']
    print(f'  Human:   n={len(human_lens):2d}  mean_len={sum(human_lens)/len(human_lens):.0f}  min={min(human_lens)}  max={max(human_lens)}')
    print(f'  ChatGPT: n={len(chatgpt_lens):2d}  mean_len={sum(chatgpt_lens)/len(chatgpt_lens):.0f}  min={min(chatgpt_lens)}  max={max(chatgpt_lens)}')

    # print file list
    print(f'\nFiles:')
    for fname, label, length in written:
        print(f'  {fname:25s}  label={label:8s}  {length} chars')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Build HC3 corpus')
    parser.add_argument('--input', default='data/HC3-Chinese-all.jsonl')
    parser.add_argument('--output', default='data')
    parser.add_argument('--n', type=int, default=20, help='Number per label')
    parser.add_argument('--min-chars', type=int, default=300)
    parser.add_argument('--max-chars', type=int, default=5000)
    args = parser.parse_args()
    build_corpus(jsonl_path=args.input, output_dir=args.output,
                 n_per_label=args.n, min_chars=args.min_chars,
                 max_chars=args.max_chars)
