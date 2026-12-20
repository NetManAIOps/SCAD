#!/usr/bin/env python3
"""Summarize the change windows and labelled cases in B.zip or an extracted B/."""
import argparse
import csv
import io
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile, ZipFile


def read_metadata(source):
    """Read text only. Do not load metric pickles or the FDG cache."""
    metadata = ('faults.csv', 'drift.txt', 'system_change.json')
    if source.is_dir():
        root = source if (source / 'faults.csv').is_file() else source / 'B'
        names = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
        return names, {key: (root / key).read_text(encoding='utf-8-sig') for key in metadata}
    with ZipFile(source) as archive:
        paths = archive.namelist()
        prefix = 'B/' if 'B/faults.csv' in paths else ''
        names = {p[len(prefix):] for p in paths if p.startswith(prefix) and not p.endswith('/')}
        return names, {key: archive.read(prefix + key).decode('utf-8-sig') for key in metadata}


def summarize(names, files):
    rows = list(csv.DictReader(io.StringIO(files['faults.csv'])))
    boundary = int(files['drift.txt'])
    windows = json.loads(files['system_change.json'])
    changes = []
    for label, (start, end) in windows:
        if start > end:
            raise ValueError('A change window ends before it starts')
        if label != 'raw':
            changes.append((label, start, end))
    counts = Counter()
    post = 0
    for row in rows:
        ts = int(row['timestamp'])
        if ts < boundary:
            continue
        post += 1
        matched = [i for i, (_, start, end) in enumerate(changes) if start <= ts <= end]
        if len(matched) != 1:
            raise ValueError(f'Post-change timestamp {ts} belongs to {len(matched)} windows')
        counts[matched[0]] += 1
    graphs = 'graph.yml' in names or all(
        f"graphs/graph_{row['timestamp']}.yml" in names for row in rows
    )
    return {
        'cases': len(rows), 'pre': len(rows) - post, 'post': post,
        'multi_root': sum(';' in row['root_cause_node'] for row in rows),
        'boundary': boundary, 'change_windows': len(changes),
        'windows_with_cases': len(counts),
        'graph_sources': graphs, 'fdg_cache': 'FDG.pkl' in names,
        'adapted_metrics': 'metrics.norm.detect.drift.mean.pkl' in names,
        'windows': [dict(label=label, start=start, end=end, cases=counts[i])
                    for i, (label, start, end) in enumerate(changes)]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='B.zip or the extracted B directory')
    parser.add_argument('--json', action='store_true', help='print the full manifest as JSON')
    args = parser.parse_args()
    try:
        report = summarize(*read_metadata(args.source))
    except (OSError, KeyError, ValueError, TypeError, BadZipFile) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print('{cases} cases ({pre} pre, {post} post), {multi_root} multi-root'.format(**report))
    print('{windows_with_cases} of {change_windows} change windows contain cases'.format(**report))
    print('Label                     Start        End          Cases')
    for w in report['windows']:
        print('{label:25} {start:<12} {end:<12} {cases:>5}'.format(**w))
    if not report['graph_sources']:
        print('No complete graph sources. A cached FDG alone cannot rebuild the graph.', file=sys.stderr)
    if not report['adapted_metrics']:
        print('The default adapted metric file is missing.', file=sys.stderr)


if __name__ == '__main__':
    main()
