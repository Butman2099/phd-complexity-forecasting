#!/usr/bin/env python3
"""Check the files of this repository against the SHA-256 checksums recorded in the pre-registration lock files.

Each protocol of the dissertation was fixed (its text, the code that implements it and, for most of them, the input
data) before the corresponding computation; the lock files store the checksums and every later amendment. The last
amendment of each lock file (05.12.2026) records the code as published here: functions and files that the final
computations do not use were removed from the repository, and a removed file is recorded with the checksum null.

Usage:  python verify_checksums.py            # summary per lock file
        python verify_checksums.py --verbose  # one line per recorded file

Statuses:
  OK              the file is identical to the last recorded version;
  REMOVED         the file was removed by an amendment (not part of the published code);
  NOT INCLUDED    a data file or derived result that is not distributed with the repository (by design);
  DIFFERS (data)  a data file you regenerated differs from the recorded one (expected if a source revised its history);
  MISMATCH        code or protocol text differs from the recorded version (should not happen);
  MISSING         code or protocol text is absent (should not happen).
The exit code is 1 if any MISMATCH or MISSING is found, otherwise 0. Standard library only.
"""
import hashlib, json, os, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
LOCKS = [
    ('chapter2', 'validation/protocol_lock.json', 'Chapter 2: validation protocol for crash precursors'),
    ('chapter2', 'validation/p4/p4_lock.json', 'Chapter 2: confirmatory test P4 (bubble signal)'),
    ('chapter3', 'protocol/protocol_lock_v2.json', 'Chapter 3: protocol v2.0 (realized volatility)'),
    ('chapter3', 'protocol/protocol_lock_v3.json', 'Chapter 3: protocol v3.0 (unified scheme, final)'),
]
DATA_DIRS = ('data/', 'features/', 'labels/', 'folds/', 'indicators/', 'validation/')
DATA_EXT = ('.csv', '.parquet', '.json', '.npz', '.xls', '.xlsx')


def sha256(path):
    """SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def recorded(lock):
    """Last recorded checksum of every file: the initial fixation, then the amendments in order."""
    cur = dict(lock['sha256'])
    for am in lock.get('amendments', []):
        if 'file' in am:
            cur[am['file']] = am['sha256_new']
        cur.update(am.get('sha256', {}))
    return cur


def is_data(rel):
    """True for a data file or a derived result (not distributed with the repository)."""
    return rel.startswith(DATA_DIRS) and rel.endswith(DATA_EXT)


def main():
    """Checks every lock file and prints a summary; returns the exit code."""
    verbose = '--verbose' in sys.argv or '-v' in sys.argv
    bad = 0
    for chapter, lock_rel, title in LOCKS:
        base = os.path.join(ROOT, chapter)
        lock = json.load(open(os.path.join(base, lock_rel), encoding='utf-8'))
        rec = recorded(lock)
        counts = {}
        lines = []
        for rel, h in sorted(rec.items()):
            p = os.path.join(base, rel)
            if h is None:
                st = 'REMOVED'
            elif not os.path.exists(p):
                st = 'NOT INCLUDED' if is_data(rel) else 'MISSING'
            elif sha256(p) == h:
                st = 'OK'
            elif is_data(rel):
                st = 'DIFFERS (data)'
            else:
                st = 'MISMATCH'
            counts[st] = counts.get(st, 0) + 1
            if st in ('MISMATCH', 'MISSING'):
                bad += 1
            if verbose or st not in ('OK', 'NOT INCLUDED', 'REMOVED'):
                lines.append(f'  {st:16s} {chapter}/{rel}')
        n_am = len(lock.get('amendments', []))
        print(f'{chapter}/{lock_rel} - {title}; fixed {lock["fixed_at"]}, amendments: {n_am}, files: {len(rec)}')
        print('  ' + ', '.join(f'{k}: {v}' for k, v in sorted(counts.items())))
        for line in lines:
            print(line)
    print(
        'RESULT:',
        (
            'all code and protocol files match their recorded checksums'
            if bad == 0
            else f'{bad} code or protocol file(s) do not match'
        ),
    )
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
