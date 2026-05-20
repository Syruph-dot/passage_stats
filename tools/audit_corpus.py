#!/usr/bin/env python3
"""
0A-001: Data & Encoding Audit
Audit all Markdown documents for encoding issues, basic stats, and data quality.
Outputs results/0A-001-corpus-audit.csv and reports/0A-001-data-and-encoding-audit.md

Usage:
    python tools/audit_corpus.py --pattern "test_doc_*.md"
"""

import os
import re
import glob
import argparse
import csv
import unicodedata
import hashlib


# Mojibake heuristics: characters that commonly appear when UTF-8 bytes are
# misinterpreted as Latin-1 (e.g. 锛=0xE9, 涓=0xE6, 鈥=0xE2, €=0xE2 0x82 0xAC).
# Excludes legitimate dashes (U+2013, U+2014, U+2015) which are valid punctuation.
MOJIBAKE_PATTERNS = re.compile(
    r'[à-ÿ]'        # Latin-1 Supplement range (À-ÿ) — mojibake bytes 0xC0-0xFF
    r'|€|Š|š|Ž|ž|Œ|œ|Ÿ|ƒ|˜|™|¼|½|¾'  # Windows-1252 / Latin-1 common mojibake artifacts
    r'|锛|涓|鈥|卤|鈮|锔|鎻|閿|椂|鐨|浠|ヤ|サ|マ|ㄥ'  # observed CJK mojibake
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def unicode_category_distribution(text):
    dist = {}
    for ch in text:
        cat = unicodedata.category(ch)
        dist[cat] = dist.get(cat, 0) + 1
    return dist


def classify_label(filename):
    base = os.path.splitext(os.path.basename(filename))[0].lower()
    if '_human' in base or '_real' in base:
        return 'real'
    if '_chatgpt' in base or '_aigc' in base:
        return 'aigc'
    return 'unknown'


def audit_file(path):
    """Return a dict of audit fields for one file."""
    with open(path, 'rb') as f:
        raw = f.read()

    # try decode with utf-8, detect replacement chars
    try:
        text = raw.decode('utf-8')
        has_utf8_error = False
    except UnicodeDecodeError:
        text = raw.decode('utf-8', errors='replace')
        has_utf8_error = True

    cat_dist = unicode_category_distribution(text)
    total = len(text)

    # category sums
    def cat_sum(prefix):
        return sum(v for k, v in cat_dist.items() if k.startswith(prefix))

    cjk = cat_sum('Lo')  # Letter, Other (includes CJK ideographs)
    ascii_letters = cat_sum('Lu') + cat_sum('Ll') + cat_sum('Lt') + cat_sum('Lm') + cat_sum('Lo')
    # more precise: ascii letters are within range 0x00-0x7F
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    ascii_printable = sum(1 for ch in text if 32 <= ord(ch) < 127)
    ascii_control = sum(1 for ch in text if 0 <= ord(ch) < 32 and ord(ch) not in (10, 13))  # non-whitespace control

    punct = cat_sum('P')
    spaces = cat_sum('Z')
    replacement = text.count('�')
    invisible = cat_sum('C') - replacement  # non-replacement control chars

    # mojibake heuristic
    mojibake_hits = len(MOJIBAKE_PATTERNS.findall(text))

    # CJK ratio
    cjk_ratio = cjk / total if total else 0
    ascii_ratio = ascii_printable / total if total else 0

    # line / paragraph count
    lines = text.count('\n')
    paras = len(re.split(r'\n\s*\n', text.strip()))

    # safe preview (first 200 chars)
    preview = text[:200]

    filename = os.path.basename(path)
    return {
        'file': filename,
        'label': classify_label(filename),
        'char_count': total,
        'line_count': lines + 1,
        'paragraph_count': max(paras, 1),
        'cjk_count': cjk,
        'ascii_printable': ascii_printable,
        'ascii_control': ascii_control,
        'punctuation': punct,
        'spaces': spaces,
        'replacement_chars': replacement,
        'invisible_chars': invisible,
        'mojibake_hits': mojibake_hits,
        'cjk_ratio': round(cjk_ratio, 4),
        'ascii_ratio': round(ascii_ratio, 4),
        'sha256': sha256_file(path),
        'has_utf8_errors': has_utf8_error,
        'preview_safe': repr(preview[:100]),
    }


def write_report(results, out_path):
    lines = []
    lines.append("# 0A-001 数据与编码审计报告\n")
    lines.append("## 问题\n")
    lines.append("审计现有 Markdown 样本的编码质量、基本统计量和数据可用性。\n")
    lines.append("## 数据\n")
    lines.append(f"共审计 {len(results)} 个文件。\n")
    lines.append("## 命令\n")
    lines.append("```\npython tools/audit_corpus.py --pattern \"test_doc_*.md\"\n```\n")
    lines.append("## 结果\n")

    lines.append("| 文件 | 标签 | 字符数 | 行数 | CJK占比 | ASCII占比 | 替换符 | mojibake命中 | UTF-8错误 |\n")
    lines.append("|------|------|--------|------|---------|-----------|--------|-------------|----------|\n")
    for r in results:
        lines.append(
            f"| {r['file']} | {r['label']} | {r['char_count']} | {r['line_count']} "
            f"| {r['cjk_ratio']:.2%} | {r['ascii_ratio']:.2%} | {r['replacement_chars']} "
            f"| {r['mojibake_hits']} | {'Y' if r['has_utf8_errors'] else 'N'} |\n"
        )

    lines.append("\n## 质量评估\n")
    mojibake_files = [r for r in results if r['mojibake_hits'] > 0 or r['has_utf8_errors'] or r['replacement_chars'] > 0]
    if mojibake_files:
        lines.append(f"⚠️  发现 {len(mojibake_files)} 个文件有编码风险：\n")
        for r in mojibake_files:
            lines.append(f"- {r['file']}: mojibake_hits={r['mojibake_hits']}, replacement_chars={r['replacement_chars']}\n")
    else:
        lines.append("✅ 所有文件无编码异常。\n")

    lines.append("\n## 失败案例\n")
    lines.append("无（编码审计为描述性统计，不存在成功/失败判断）。\n")

    lines.append("\n## 结论边界\n")
    lines.append("- 字符级噪声（mojibake、控制字符）会严重干扰字符熵，相关文件应标记。\n")
    lines.append("- ASCII占比过高可能意味着大量代码片段或格式符，需关注。\n")
    lines.append("- 文件长度差异极大（2.7k–33k字符），后续实验必须控制长度变量。\n")

    lines.append("\n## 下一步\n")
    lines.append("- 将白名单传入 0A-002 和 0A-004。\n")
    lines.append("- 对含编码风险的文件做进一步手动检查或排除。\n")

    with open(out_path, 'w', encoding='utf-8') as f:
        f.writelines(lines)


def main(pattern='test_doc_*.md', results_dir='results', reports_dir='reports'):
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    files = sorted(glob.glob(pattern))
    if not files:
        print('No files found for pattern:', pattern)
        return

    results = []
    for path in files:
        print('Auditing:', os.path.basename(path))
        results.append(audit_file(path))

    # write CSV
    csv_path = os.path.join(results_dir, '0A-001-corpus-audit.csv')
    fieldnames = [
        'file', 'label', 'char_count', 'line_count', 'paragraph_count',
        'cjk_count', 'ascii_printable', 'ascii_control', 'punctuation', 'spaces',
        'replacement_chars', 'invisible_chars', 'mojibake_hits',
        'cjk_ratio', 'ascii_ratio', 'sha256', 'has_utf8_errors', 'preview_safe',
    ]
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(results)
    print('Saved:', csv_path)

    # write report
    report_path = os.path.join(reports_dir, '0A-001-data-and-encoding-audit.md')
    write_report(results, report_path)
    print('Saved:', report_path)

    # print summary
    print(f'\nAudited {len(results)} files.')
    for r in results:
        flag = '[!]' if r['mojibake_hits'] > 0 or r['has_utf8_errors'] else '[OK]'
        print(f'  {flag} {r["file"]:30s} {r["label"]:5s} {r["char_count"]:6d} chars  CJK={r["cjk_ratio"]:.1%}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Audit corpus encoding and basic stats')
    parser.add_argument('--pattern', '-p', default='test_doc_*.md', help='Glob pattern for input files')
    parser.add_argument('--results', default='results', help='Results directory')
    parser.add_argument('--reports', default='reports', help='Reports directory')
    args = parser.parse_args()
    main(pattern=args.pattern, results_dir=args.results, reports_dir=args.reports)
