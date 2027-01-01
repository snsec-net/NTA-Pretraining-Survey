#!/usr/bin/env python3
"""Survey estimates from the records beside this file. Python 3.10+, standard library.

Run python3 recompute.py for a summary or add --json for the full tables. The
last part of the summary lists the numbers of the article by section.
All differences, shares and medians use unrounded decimal scores. Round once
at display precision, with ties away from zero. G denotes a gain in points
and R the percentage of the gap closed. A perfect reference has no R.

Each interval starts the same sequence of 4,000 whole-study draws. Study
numbers are sorted as strings. Ordinary strata draw within the stratum.
Reference bands in the gain plot filter AFTER drawing all eligible studies
in the panel. The difference of classical medians uses one draw from the
union of studies per replicate. Undefined replicates do not enter percentiles.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from functools import lru_cache
from itertools import accumulate, combinations
import json
from math import sqrt
from pathlib import Path
import random
import re
from statistics import median, quantiles
from textwrap import fill

HERE = Path(__file__).resolve().parent
SEED, DRAWS = 20261227, 4000
TESTS = ('T1', 'T2', 'T3', 'T4', 'T5')
FLAGS = (*TESTS, 'classical_model', 'repeated_runs', 'inference_cost', 'memory', 'classical_cost')
VENUES = ('selected venues', 'other venues', 'preprints and reports')
SEARCH = ('first', 'second', 'sweep')
OBS = ('packets or messages', 'flows or larger units', 'unit unspecified')
HOLDOUT = ('by group', 'by time', 'other dataset or network')
UNKNOWN = 'not described'
SPLITS = ('observation partition', 'group, time or network', 'published', UNKNOWN)
COMPONENTS = ('input', 'objective', 'corpus', 'unit', 'use')
CODES = {
    'input': ('raw bytes', 'protocol fields', 'packet sequences', 'flow statistics',
              'host and flow relations', 'text or names', UNKNOWN),
    'objective': ('masked modeling', 'next token', 'context', 'contrastive learning',
                  'graph pretext', 'autoencoding', 'additional labels', 'distillation', 'other'),
    'corpus': ('task data', 'separate corpus', 'both', UNKNOWN),
    'unit': ('packet', 'flow', 'trace', 'window', 'host', 'graph', UNKNOWN),
    'use': ('full fine-tuning', 'frozen encoder', 'parameter-efficient tuning',
            'updates with new data', UNKNOWN),
    'split': (*OBS, *HOLDOUT, 'published split', UNKNOWN),
}
FAMILIES = ('relations and hosts', 'raw bytes', 'packet sequences', 'flow statistics',
            'protocol fields', 'text or names', UNKNOWN)
PERIODS = {'all': (2015, 2027), '2015-2022': (2015, 2022), '2023-2024': (2023, 2024),
           '2025': (2025, 2025), '2026-2027': (2026, 2027)}
LAG_PERIODS = {'all': (2015, 2027), '2015-2023': (2015, 2023), '2024': (2024, 2024),
               '2025': (2025, 2025), '2026-2027': (2026, 2027)}
BANDS = ('below 60', '60 to 80', '80 to 90', '90 and above')
TASKS = ('application or service', 'attack or malware', 'other')
FIELDS = ('same', 'other', 'unclear')
NONE = 'same training, no pretraining left'
START = NONE + ', random start stated'
TUNED = NONE + ', full fine-tuning alone'
KINDS = ('part', 'path', 'unclear')
ENCODERS = ('transformer', 'convolutional', 'dense', 'recurrent', 'state space', 'graph network',
            'shallow embedding', 'other', UNKNOWN)
DOWNSTREAM = ('applications and services', 'website visits', 'devices, hosts and domains',
              'intrusions and malware', 'performance and demand', 'traffic generation', 'other')
REPORTED = {'fpr': 'false-positive rate', 'fixed': 'detection rate at a fixed low rate', 'evasion': 'test of evasion',
            'evasion_ref': 'the same with less or no pretraining', 'sampled': 'records from sampled packets',
            'oneway': 'a single direction', 'quic': 'QUIC traffic'}
ERAS = {'2015-2022': (2015, 2022), '2023-2025': (2023, 2025), '2026-2027': (2026, 2027), 'all': (2015, 2027)}
# Rows of the taxonomy figure. A row with several codes counts a study once.
CHOICES = {
    'unit': {**{k: (k,) for k in ('packet', 'flow', 'window', 'trace')}, 'host or graph': ('host', 'graph')},
    'input': {k: (k,) for k in CODES['input'][:-1]},
    'objective': {k: (k,) for k in ('masked modeling', 'next token', 'contrastive learning', 'context',
                                    'graph pretext', 'other')},
    'encoder': {**{k: (k,) for k in (*ENCODERS[:6], 'language model', 'shallow embedding')},
                'other or not described': ('other', UNKNOWN)},
    'corpus': {k: (k,) for k in CODES['corpus'][:-1]},
    'use': {k: (k,) for k in CODES['use'][:-1]},
    'task': {k: (k,) for k in DOWNSTREAM[:-1]},
}
# Methods that recognize an application or a website by a fingerprint of its packets.
CLASSICAL = ('fingerprinting', 'tree', 'other')      # kinds of the classical models
SUBTASKS = ('mobile demand', 'link or flow volumes', 'faults', 'delay', 'user experience', 'control', 'other')
# Datasets that allow a test after a change of time, users, or protocol and that `known` does not track, by their names in corpora.csv.
CHANGED = {'UCDAVIS19': r'uc[- ]?davis|rezaei and liu', 'CipherSpectrum': 'cipherspectrum', 'CESNET-QUIC22': 'cesnet-quic22',
           'Kyoto-2006+': 'kyoto'}
SEQUENCES = {'raw bytes', 'packet sequences'}


def flow_records(paper):
    """Flow statistics with or without protocol fields and no other input, whatever the unit."""
    return paper['codes']['input'] - {'protocol fields'} == {'flow statistics'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name, required, optional=''):
    path = HERE / (name + '.csv')
    require(not path.is_symlink(), 'Expected a local file: ' + name)
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        fields = required.split()
        require(len(header) == len(set(header)) and all(h.strip() for h in header)
                and set(fields + optional.split()) <= set(header), 'Invalid header in ' + name)
        rows = []
        for row in reader:
            require(None not in row and None not in row.values() and
                    all(row[k].strip() for k in fields), f'Malformed {name} line {reader.line_num}')
            rows.append(row)
    require(rows, 'Empty ' + name)
    return rows


def index(rows, column='study', expected=None):
    result = {}
    for row in rows:
        key = row[column]
        require(key and key not in result, f'Duplicate or missing {column} {key}')
        result[key] = row
    if expected is not None:
        require(result.keys() == set(expected), f'Inconsistent {column} list')
    return result


def ordered(name, prefix, fields, optional=''):
    rows = read(name, 'key study ' + fields, optional)
    keys = [r['key'] for r in rows]
    require(all(re.fullmatch(prefix + '[1-9][0-9]*', k) for k in keys)
            and all(int(a[1:]) < int(b[1:]) for a, b in zip(keys, keys[1:])),
            'Wrong, repeated or reordered keys in ' + name)
    return {r['key']: r for r in rows}


def number(s, percent=True):
    require(isinstance(s, str) and re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)', s),
            f'Invalid number {s!r}')
    value = Decimal(s)
    require(not percent or 0 <= value <= 100, f'Out of range {s}')
    return value


def display(x, digits=1):
    if x is None:
        return None
    if isinstance(x, float):
        x = format(x, '.15g')
    rounded = Decimal(x).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return float(rounded) if rounded else 0.0


def pct(n, total):
    return display(Decimal(100) * n / total) if total else None


def family(s):
    if s['unit'] in ('host', 'graph') or 'host and flow relations' in s['codes']['input']:
        return FAMILIES[0]
    return next(f for f in FAMILIES[1:] if f in s['codes']['input'])


def valid_route(row):
    # Retrieval of some first-search records passed to the second search.
    return row['search'] in SEARCH and (row['first_seen'] == row['search'] or
                                        (row['first_seen'], row['search']) == ('first', 'second'))


def studies():
    rows = read('studies', 'no year search first_seen venue_group ' + ' '.join((*CODES, *FLAGS)))
    studies = index(rows, 'no')
    pubs = index(read('publications', 'study venue_group'), expected=studies)
    searches = index(read('selection', 'no search first_seen result'), 'no', studies)
    uses = index(read('input_use', 'study input use text_input update_kind'), expected=studies)
    for no, s in studies.items():
        require(re.fullmatch('[1-9][0-9]*', no) and re.fullmatch('[0-9]{4}', s['year'])
                and 2015 <= int(s['year']) <= 2027 and s['venue_group'] in VENUES
                and s['venue_group'] == pubs[no]['venue_group'] and valid_route(s)
                and s['first_seen'] == searches[no]['first_seen']
                and searches[no]['result'] == 'counted' and s['search'] == searches[no]['search'],
                'Invalid study, venue or search ' + no)
        require(all(s[k] in ('yes', 'no') for k in FLAGS)
                and (s['classical_cost'] == 'no' or s['classical_model'] == s['inference_cost'] == 'yes')
                and (s['T5'] == 'no' or s['T1'] == 'yes'), 'Invalid study flags ' + no)
        s['codes'] = {}
        for k, choices in CODES.items():
            values = s[k].split('; ')
            codes = frozenset(values)
            require(codes <= set(choices) and len(codes) == len(values)
                    and (len(codes) == 1 or (UNKNOWN not in codes and k not in ('unit', 'corpus'))),
                    f'Invalid {k} for study {no}')
            s['codes'][k] = codes
        u = uses[no]
        require(u['input'] == s['input'] and u['use'] == s['use']
                and u['text_input'] in ('yes', 'no', 'unclear')
                and (u['text_input'] == 'yes') == ('text or names' in s['codes']['input'])
                and u['update_kind'] in ('none', 'live', 'replay', 'staged')
                and (u['update_kind'] in ('live', 'replay', 'staged')) ==
                ('updates with new data' in s['codes']['use']), 'Inconsistent input or use ' + no)
        split = s['codes']['split']
        require((s['T3'] == 'no' or 'other dataset or network' in split) and (s['T4'] == 'no' or 'by time' in split),
                'A test on another network or on later traffic that the split leaves out ' + no)
        s['partition'] = (SPLITS[0] if split.intersection(OBS) else
                          SPLITS[1] if split.intersection(HOLDOUT) else
                          SPLITS[2] if 'published split' in split else UNKNOWN)
        s['family'] = family(s)
        s['update'] = u['update_kind']
        s['text'] = u['text_input']
        s['tests'] = {t for t in TESTS if s[t] == 'yes'}
    return studies


def coverage(study_rows, gains):
    """Trace every T1 study to the scored comparisons or one exclusion reason."""
    eligible = {n for n, s in study_rows.items() if s['T1'] == 'yes'}
    rows = index(read('gain_coverage', 'study keys status place basis several_labels'), expected=eligible)
    require(list(rows) == sorted(eligible, key=int), 'Unordered T1 scope')
    keys = defaultdict(list)
    for key, g in gains.items():
        require(g['study'] in eligible, 'Comparison outside T1 ' + key)
        keys[g['study']].append(key)
    for no, r in rows.items():
        require(r['keys'] == (' '.join(keys[no]) or '-') and
                r['status'] in ('included', 'repeat', 'scope', 'scale', 'partial', 'unavailable') and
                (r['status'] == 'included') == bool(keys[no]) and len(r['place']) >= 5 and
                len(r['basis']) >= 24 and r['several_labels'] in ('yes', 'no'), 'Inconsistent T1 coverage for study ' + no)
    return Counter(r['status'] for r in rows.values())


def comparisons(S):
    shared = 'dataset table page edition page_basis metric pretrained_model'
    g = ordered('gain', 'G', shared + ' with_pretraining from_scratch same_training task task_group benchmark mixture', 'note')
    refs = ordered('reference_check', 'G', shared + ' with_pretraining from_scratch pretraining_left random_start_stated label')
    axes = ordered('architecture', 'G', 'architecture training same_training locator architecture_basis training_basis qualification')
    c = ordered('classical', 'C', shared + ' pretrained classical_model classical fields score_scale better unit classical_kind intrusion_benchmark')
    f = ordered('frozen', 'F', 'dataset table page edition page_basis metric full frozen condition full_model frozen_model',
                'scratch scratch_model')
    controls = ordered('frozen_controls', 'F', 'gain_key pretraining_left random_start_stated explicit_control')
    require(list(g) == list(refs) == list(axes), 'Gain, reference and architecture keys differ')
    require(list(controls) == [k for k in f if f[k]['scratch']], 'Frozen control keys differ')
    records = {**c, **g, **f}
    checks = index(read('design_checks', 'key study flags recurring common_weights'), 'key', records)
    require(list(checks) == list(records), 'Reordered design checks')
    for key, row in records.items():
        require(row['study'] in S and row['study'] == checks[key]['study'], 'Wrong study for ' + key)
        row['paper'] = S[row['study']]
        row['doubt'], row['flags'] = checks[key]['flags'] != '-', set(checks[key]['flags'].split('; '))
        row['clean'] = (checks[key]['flags'] == checks[key]['recurring'] == '-'
                        and checks[key]['common_weights'] != 'outside')
    for k, r in g.items():
        ref, assessment = refs[k], axes[k]
        require(all(r[field] == ref[field] for field in
                    ('study', 'with_pretraining', 'from_scratch', 'dataset', 'metric', 'table',
                     'edition', 'page_basis', 'pretrained_model')) and r['paper']['T1'] == 'yes'
                and r['task_group'] in TASKS and r['note'].strip().lower() in ('', 'single class')
                and set(r['benchmark'].split('; ')) <= {'ISCX-VPN', 'USTC-TFC', '-'}
                and r['mixture'] in (('-',) if r['benchmark'] == '-' else ('yes', 'no'))
                and ref['pretraining_left'] in ('none', 'some', 'not clear')
                and ref['random_start_stated'] in ('yes', 'no'), 'Invalid gain or reference ' + k)
        codes = {assessment['architecture'], assessment['training']}
        match = 'no' if 'different' in codes else 'unclear' if 'unclear' in codes else 'yes'
        require(codes <= {'explicit', 'inferred', 'different', 'unclear'}
                and assessment['study'] == r['study'] and assessment['same_training'] == r['same_training'] == match,
                'Inconsistent match ' + k)
        a, b = number(r['with_pretraining']), number(r['from_scratch'])
        r.update(b=b, d=a-b, R=100*(a-b)/(100-b) if b < 100 else None,
                 band=BANDS[sum(b >= end for end in (60, 80, 90))],
                 direct=codes == {'explicit'}, axes=assessment, left=ref['pretraining_left'],
                 start=ref['random_start_stated'], single=r['note'].strip().lower() == 'single class')
    for k, r in c.items():
        # The name of a measure without a maximum states its direction. Otherwise the two columns decide.
        native, lower = r['score_scale'] == 'native', r['better'] == 'lower'
        require(r['fields'] in FIELDS and r['paper']['classical_model'] == 'yes'
                and r['score_scale'] in ('native', 'percent') and r['better'] in ('lower', 'higher')
                and ('lower is better' in r['metric']) == (native and lower)
                and r['classical_kind'] in CLASSICAL and r['intrusion_benchmark'] in ('yes', 'no'), 'Invalid classical comparison ' + k)
        a, b = number(r['pretrained'], not native), number(r['classical'], not native)
        r['d'] = None if native else b-a if r['better'] == 'lower' else a-b
    linked = set()
    for k, r in f.items():
        require({'full fine-tuning', 'frozen encoder'} <= r['paper']['codes']['use']
                and r['condition'] in ('same distribution', 'few labels', 'later period', 'other', UNKNOWN)
                and bool(r['scratch']) == bool(r['scratch_model'].strip()), 'Invalid tuning pair ' + k)
        a, b = number(r['full']), number(r['frozen'])
        r['d'] = a-b
        if not r['scratch']:
            continue
        control = controls[k]
        target = control['gain_key']
        require(target in g and target not in linked, 'Missing or repeated control for ' + k)
        linked.add(target)
        v = g[target]
        scratch = number(r['scratch'])
        explicit = v['left'] == 'none' and v['start'] == 'yes'
        require(control['study'] == r['study'] == v['study'] and r['edition'] == v['edition']
                and r['metric'].removesuffix('-score') == v['metric'].removesuffix('-score')
                and scratch == v['b'] and a == number(v['with_pretraining']) and v['same_training'] == 'yes'
                and control['pretraining_left'] == v['left'] and control['random_start_stated'] == v['start']
                and control['explicit_control'] == ('yes' if explicit else 'no'), 'Wrong third arm ' + k)
        r.update(fixed=b-scratch, tuned=a-scratch, none=v['left'] == 'none', explicit=explicit)
    return g, list(c.values()), list(f.values())


def sides(matched):
    """What both models of each matched pair receive: the input and the number of labels."""
    records = ordered('matched_inputs', 'G', 'input labels locator', 'input_basis labels_basis note')
    require([(k, r['study']) for k, r in records.items()] == [(r['key'], r['study']) for r in matched],
            'Matched pairs and their inputs differ')
    for key, r in records.items():
        for field, others in (('input', ('different',)), ('labels', ('different', 'unclear'))):
            require(r[field + '_basis'] in {'same': ('stated', 'implied'), **dict.fromkeys(others, ('-',))}.get(r[field], ()),
                    f'Invalid {field} of ' + key)
    rows = records.values()
    return {**{f'{field}, {basis}': sum(r[field] == 'same' and r[field + '_basis'] == basis for r in rows)
               for field in ('input', 'labels') for basis in ('stated', 'implied')},
            'input, different': sum(r['input'] == 'different' for r in rows),
            'labels, unclear': sum(r['labels'] == 'unclear' for r in rows),
            'labels, different': sum(r['labels'] == 'different' for r in rows),
            'pairs with the same input': effect([r for r in matched if records[r['key']]['input'] == 'same'], True)}


def lacking(rows, matched):
    """What each reference lacks, compared with the pretrained model. A pair that the file does not list has a reference without pretraining."""
    g, records = {r['key']: r for r in rows}, ordered('reference_kind', 'G', 'kind place passage')
    for key, r in records.items():
        require(key in g and g[key]['study'] == r['study'] and r['kind'] in (*KINDS, 'none')
                and (r['kind'] == 'none') == (g[key]['left'] == 'none'), 'Invalid kind of the reference ' + key)
    missing = [key for key, r in g.items() if r['left'] != 'none' and key not in records]
    require(not missing, 'References without a kind: ' + ', '.join(missing[:6]))
    kind = {key: records[key]['kind'] if key in records else 'none' for key in g}

    def counts(sample):
        found = Counter(kind[r['key']] for r in sample)
        return {k: found[k] for k in ('none', *KINDS)}
    return {'all pairs': counts(rows), 'matched pairs': counts(matched),
            'matched pairs without path': effect([r for r in matched if kind[r['key']] != 'path'], True)}


def sweeps(S, g, matched):
    """Pairs that differ in the amount of the same pretraining, in some with other settings. They enter no other result. Here they stand beside the matched pairs."""
    rows = []
    for key, r in ordered('effort', 'G', 'dataset metric with_pretraining from_scratch same_training amount reference_amount other_difference '
                          'pretrained_model reference_model table page edition page_basis place passage').items():
        require(key not in g and r['study'] in S and r['same_training'] == 'yes' and r['amount'] != r['reference_amount'], 'Invalid pair in effort.csv ' + key)
        a, b = number(r['with_pretraining']), number(r['from_scratch'])
        rows.append(dict(r, b=b, d=a-b, R=100*(a-b)/(100-b) if b < 100 else None))
    return {'pairs that differ in the amount': effect(rows), 'matched pairs with them': effect([*matched, *rows], True)}


def steps(g, classical):
    """Join each matched pair with the best classical score of the same test. Compare with steps.csv."""
    c = {r['key']: r for r in classical}
    seen, best = set(), {}
    for link in read('shared_scores', 'study key_c key_g shared place'):
        pair, codes = (link['key_c'], link['key_g']), link['shared'].split(',')
        name = ' and '.join(pair)
        require(pair not in seen and pair[0] in c and pair[1] in g
                and link['study'] == c[pair[0]]['study'] == g[pair[1]]['study'], 'Wrong or repeated link ' + name)
        require(codes == sorted(set(codes)) and set(codes) <= {'11', '12', '21', '22'}, 'Invalid link code ' + name)
        seen.add(pair)
        a, b = c[pair[0]], g[pair[1]]
        for i, j in codes:
            x = number(a[('pretrained', 'classical')[int(i)-1]], False)
            y = number(b[('with_pretraining', 'from_scratch')[int(j)-1]], False)
            # One report can print a result with fewer digits in another place.
            unit = Decimal(1).scaleb(max(x.as_tuple().exponent, y.as_tuple().exponent))
            require(x == y or abs(x-y) < unit, 'Unequal shared score ' + name)
        if '11' in codes and b['same_training'] == 'yes' and (a['score_scale'], a['better']) == ('percent', 'higher'):
            old = best.get(pair[1])
            if old is None or number(a['classical']) > number(old['classical']):
                best[pair[1]] = a
    tests = [dict(key_c=a['key'], key_g=k, study=a['study'], metric=a['metric'], classical_model=a['classical_model'],
                  input=a['fields'], classical=a['classical'], reference=g[k]['from_scratch'], pretrained=a['pretrained'])
             for k, a in sorted(best.items(), key=lambda item: int(item[0][1:]))]
    require(tests, 'No test with three models')
    listed = read('steps', ' '.join(tests[0]))
    require(len(listed) == len(tests), 'Missing or extra test in steps')
    for row, test in zip(listed, tests):
        require(all(row[k] == v for k, v in test.items()), 'Test in steps does not follow from the pairs ' + row['key_g'])
        scores = {k: number(test[k]) for k in ('classical', 'reference', 'pretrained')}
        test.update(scores, sequences=not SEQUENCES.isdisjoint(c[test['key_c']]['paper']['codes']['input']),
                    fingerprint=c[test['key_c']]['classical_kind'] == 'fingerprinting')
    return tests


def measures(rows):
    """Codes can overlap. Partition classes are exclusive."""
    counts = Counter()
    for s in rows:
        for field, codes in s['codes'].items():
            counts.update(field + ': ' + x for x in codes)
        counts.update(k for k in FLAGS if s[k] == 'yes')
        counts[s['partition']] += 1
        counts['none of T1 to T5'] += not s['tests']
        counts['none of T1 to T4'] += not (s['tests'] - {'T5'})
        counts['corpus: separate, alone or with task data'] += s['corpus'] in ('separate corpus', 'both')
        counts['objective: context or next token'] += bool(s['codes']['objective'] & {'context', 'next token'})
        counts['unit: trace or window'] += s['unit'] in ('trace', 'window')
        counts['unit: host or graph'] += s['unit'] in ('host', 'graph')
        counts['objective: autoencoding, labels, or distillation'] += bool(
            s['codes']['objective'] & {'autoencoding', 'additional labels', 'distillation'})
        counts.update('task: ' + k for k in s['choices']['task'])
        counts.update('encoder: ' + k for k, codes in CHOICES['encoder'].items() if s['choices']['encoder'] & {*codes})
        counts['two or more inputs'] += len(s['codes']['input']) > 1
        counts['two or more objectives'] += len(s['codes']['objective']) > 1
    return counts


def shares(rows):
    counts = measures(rows)
    labels = ([k + ': ' + v for k, choices in CODES.items() for v in choices] +
              [*FLAGS, *SPLITS, 'none of T1 to T5', 'none of T1 to T4',
               'corpus: separate, alone or with task data', 'objective: context or next token',
               'unit: trace or window', 'unit: host or graph', 'two or more inputs', 'two or more objectives',
               'objective: autoencoding, labels, or distillation',
               *('encoder: ' + k for k in CHOICES['encoder']), *('task: ' + k for k in DOWNSTREAM)])
    return {'studies': len(rows), **{key: pct(counts[key], len(rows)) for key in labels}}


def periods(rows, bins=PERIODS):
    return {name: shares([s for s in rows if lo <= int(s['year']) <= hi])
            for name, (lo, hi) in bins.items()}


def part(n, total):
    return {'count': n, 'of': total, 'percent': pct(n, total)}


def eras(rows, test):
    """Studies that pass a test, per period of the figures."""
    result = {}
    for label, (lo, hi) in ERAS.items():
        sample = [s for s in rows if lo <= int(s['year']) <= hi]
        result[label] = part(sum(map(test, sample)), len(sample))
    return result


def families(S):
    """Add the encoder and task families. Both can have several values in a study."""
    rows = index(read('families', 'study encoder language_model task task_main subtask'), expected=S)
    require(list(rows) == list(S), 'Reordered families')
    for no, r in rows.items():
        encoders, tasks = (r[k].split('; ') for k in ('encoder', 'task'))
        for codes, choices in ((encoders, ENCODERS), (tasks, DOWNSTREAM)):
            require(len(codes) == len(set(codes)) and set(codes) <= set(choices)
                    and (codes == [UNKNOWN] or UNKNOWN not in codes), 'Invalid encoder or task for study ' + no)
        require(r['language_model'] in ('yes', 'no') and r['task_main'] in tasks
                and r['subtask'] in (SUBTASKS if r['task_main'] == 'performance and demand' else ('-',)),
                'Invalid language model, main task, or subtask for study ' + no)
        # Starting from the weights of a language model is one more family of the figure.
        S[no]['choices'] = {**{k: S[no]['codes'][k] for k in COMPONENTS}, 'task': set(tasks),
                            'encoder': {*encoders, *(['language model'] if r['language_model'] == 'yes' else [])}}
        S[no]['task_main'], S[no]['subtask'] = r['task_main'], r['subtask']


def reporting(S):
    """Studies per period that report false alarms, a test of evasion and records as an operator sees them."""
    rows = index(read('reporting', 'study places gradient ' + ' '.join(REPORTED)), expected=S)
    require(list(rows) == list(S), 'Reordered facts on reporting')
    for no, r in rows.items():
        require(all(r[k] in ('yes', 'no') for k in REPORTED if k != 'evasion_ref')
                and r['evasion_ref'] in (('-',) if r['evasion'] == 'no' else ('yes', 'no'))
                and r['gradient'] in (('yes', 'no', 'unclear') if r['evasion_ref'] == 'yes' else ('-',))
                and (r['places'] != '-' or 'yes' not in r.values()),
                'Invalid facts on reporting of study ' + no)
        S[no]['gradient'] = r['gradient']
    samples = {'all studies': list(S.values()),
               'intrusions and malware as the main task': [s for s in S.values() if s['task_main'] == 'intrusions and malware']}
    return {label: {name: eras(sample, lambda s: rows[s['no']][k] == 'yes') for k, name in REPORTED.items()}
            for label, sample in samples.items()}


def labels(S, g):
    """Gain and share of the gap at the smallest and at the largest number of labels of a test."""
    rows, seen = [], set()
    varies = {r['study'] for r in read('gain_coverage', 'study several_labels') if r['several_labels'] == 'yes'}
    for r in read('labels', 'study test measure unit low low_ref low_pre high high_ref high_pre matched pair printed_in place counted one_per_study'):
        name = 'Test with several numbers of labels in study ' + r['study']
        require(r['study'] in S and S[r['study']]['T1'] == 'yes' and (r['study'], r['test']) not in seen, 'Unknown or repeated ' + name)
        seen.add((r['study'], r['test']))
        require(r['study'] in varies and r['one_per_study'] in ('yes', 'no') and (r['one_per_study'] == 'no' or r['counted'] == 'yes'),
                'Invalid choice of the ' + name)
        require(r['matched'] in ('yes', 'no', 'unclear') and r['counted'] in ('yes', 'no') and r['printed_in'] in ('table', 'figure', 'text')
                and (r['pair'] == '-' or r['pair'] in g and (g[r['pair']]['study'], g[r['pair']]['same_training']) == (r['study'], r['matched'])),
                'Invalid code: ' + name)
        for k in ('low_ref', 'low_pre', 'high_ref', 'high_pre'):
            r[k] = number(r[k])
        require(r['low'] == '-' and r['counted'] == 'no' or number(r['low'], False) < number(r['high'], False), 'Invalid order: ' + name)
        for end in ('low', 'high'):
            b, a = r[end + '_ref'], r[end + '_pre']
            r[end + '_gain'], r[end + '_share'] = a-b, 100*(a-b)/(100-b) if b < 100 else None
        if None in (r['low_share'], r['high_share']):
            r['low_share'] = r['high_share'] = None
        rows.append(r)

    def middle(sample, field):
        values = [r[field] for r in sample if r[field] is not None]
        return {'median': display(median(values)), 'interval': rounded(median_interval(by_study(sample, field)))} if values else None

    def tests(sample):
        return {'tests': len(sample), 'studies': len({r['study'] for r in sample}),
                **{f'{name} with the {k} labels': middle(sample, f'{end}_{field}') for end, k in (('low', 'fewest'), ('high', 'most'))
                   for name, field in (('gain', 'gain'), ('share', 'share'))},
                **{f'reference with the {k} labels': display(median(r[end + '_ref'] for r in sample)) if sample else None
                   for end, k in (('low', 'fewest'), ('high', 'most'))},
                **{f'losses with the {k} labels': sum(r[end + '_gain'] < 0 for r in sample) for end, k in (('low', 'fewest'), ('high', 'most'))},
                'fewest labels reach the reference with the most': sum(r['low_pre'] >= r['high_ref'] for r in sample)}
    used = [r for r in rows if r['counted'] == 'yes']
    chosen = [r for r in used if r['one_per_study'] == 'yes']
    require(sorted(r['study'] for r in chosen) == sorted({r['study'] for r in used}), 'Not one test of each study with several numbers of labels')
    return {'studies that score the pretrained model at several numbers': len(varies),
            'recorded tests': len(rows), 'all': tests(used), 'matched models': tests([r for r in used if r['matched'] == 'yes']),
            'one test per study': tests(chosen),
            'printed scores': tests([r for r in used if r['printed_in'] != 'figure'])}


def per_site(test):
    """Labels per site, or per monitored site in the open world. None if the test counts them in another way or does not state them."""
    found = re.fullmatch(r'(\d+) per (?:site|monitored site plus .+)', test['labels'])
    return int(found[1]) if found else None


def by_others(S, G):
    """Published encoders in the tests of other groups. A test is ahead or behind if the scores differ by more than one point."""
    rows, seen = [], set()
    for r in read('outside', 'study title link by encoder encoder_input reference dataset condition change labels measure pretrained comparison '
                  'printed_in place counted reason'):
        key = tuple(r[k] for k in ('title', 'encoder', 'reference', 'dataset', 'change', 'labels'))
        require(key not in seen and (r['study'] == '-' or r['study'] in S), 'Repeated test or unknown study in outside.csv')
        seen.add(key)
        require((r['reference'] == 'none') == (r['comparison'] == '-') and not (r['reference'] == 'none' and r['counted'] == 'yes'),
                'Invalid reference in outside.csv: ' + r['title'])
        require(r['counted'] in ('yes', 'no') and (r['counted'] == 'yes') == (r['reason'] == '-') and r['by'] in ('rival', 'evaluation')
                and r['condition'] in ('familiar', 'new to the corpus', 'new to the training labels'), 'Invalid code in outside.csv: ' + r['title'])
        if r['counted'] == 'yes':
            a, b = number(r['pretrained']), number(r['comparison'])
            rows.append(dict(r, d=a-b, R=100*(a-b)/(100-b) if b < 100 else None))

    order = {title: i for i, title in enumerate(dict.fromkeys(r['title'] for r in rows))}

    def tally(sample):
        result = {'tests': len(sample), 'sources': len({r['title'] for r in sample}), 'ahead': sum(r['d'] > 1 for r in sample),
                  'within one point': sum(abs(r['d']) <= 1 for r in sample), 'behind': sum(r['d'] < -1 for r in sample),
                  'median': display(median(r['d'] for r in sample)) if sample else None}
        for name, k in (('interval', 'd'), ('share of the gap', 'R')):
            groups = defaultdict(list)
            for r in sample:
                if r[k] is not None:
                    groups[order[r['title']]].append(r[k])
            if k == 'R' and groups:
                result[name] = display(median(x for v in groups.values() for x in v))
            # A draw takes whole sources.
            if result['sources'] > 2:
                result['interval' if k == 'd' else 'interval of the share'] = rounded(median_interval(groups), 2)
        return result

    def higher(pairs):
        return part(sum(a > b for a, b in pairs), len(pairs))

    def split(sample, key):
        groups = defaultdict(list)
        for r in sample:
            groups[key(r)].append(r)
        return dict(sorted(groups.items(), key=lambda x: -len(x[1])))
    fresh = [r for r in rows if r['reference'] == 'random weights']
    net = [r for r in fresh if r['encoder'] == 'NetCLR']
    few = split(net, lambda r: per_site(r) is not None)
    altered = split(net, lambda r: 'defense' in r['change'])
    single = defaultdict(list)
    for r in read('outside_scores', 'study dataset item pretrained comparison'):
        require(r['study'] in S, 'Unknown study in outside_scores.csv')
        if r['item'] != 'condition 0':      # the condition without any disturbance
            single[r['study']].append((number(r['pretrained']), number(r['comparison'])))
    matched = [r for r in G if r['same_training'] == 'yes']
    return {'against random weights': tally(fresh), 'against random weights, pretrained higher': higher([(r['d'], 0) for r in fresh]),
            'matched pairs, pretrained higher': higher([(r['d'], 0) for r in matched]),
            'familiar conditions': tally([r for r in fresh if r['condition'] == 'familiar']),
            'changed conditions': tally([r for r in fresh if r['condition'] != 'familiar']),
            'NetCLR': tally(net), 'NetCLR, five labels per site': tally([r for r in net if per_site(r) == 5]),
            'NetCLR, ten labels per site': tally([r for r in net if per_site(r) == 10]),
            'by encoder': {name: tally(v) for name, v in split(sorted(fresh, key=lambda r: r['encoder']), lambda r: r['encoder']).items()},
            'NetCLR, at most ten labels per site': tally(few[True]), 'NetCLR, more labels': tally(few[False]),
            'NetCLR, visits altered by a defense': tally(altered[True]), 'NetCLR, other visits': tally(altered[False]),
            'NetCLR, with unmonitored sites': tally([r for r in net if re.search('unmonitored|open world', r['dataset'])]),
            'encoders of bytes': tally([r for r in fresh if r['encoder_input'] == 'bytes']),
            'scores from plots': sum(r['printed_in'] == 'figure' for r in fresh),
            'both scores below 10': sum(max(number(r['pretrained']), number(r['comparison'])) < 10 for r in fresh),
            'by source and encoder': {title: {name: tally(v) for name, v in split(sorted(x, key=lambda r: r['encoder']), lambda r: r['encoder']).items()}
                                      for title, x in split(fresh, lambda r: r['title']).items()},
            'single scores, pretrained higher': {'study ' + no: higher(v) for no, v in single.items()}}


def models(S):
    """What the reports on the models of the article's two tables of models state and offer."""
    rows = index(read('models', 'study model parameters_millions pretraining_time time_covers code_link weights_mentioned public_weights'))
    require(rows.keys() <= S.keys(), 'Model of an unknown study')
    sizes = []
    for no, r in rows.items():
        require(r['time_covers'] in ('all', 'part', '-') and (r['time_covers'] == '-') == (r['pretraining_time'] == '-')
                and re.fullmatch(r'-|announced|https://\S+', r['code_link']) and r['public_weights'] in ('yes', 'none known')
                and r['weights_mentioned'] in ('yes', 'no'),
                'Invalid model facts of study ' + no)
        # Sizes stand outside the parentheses. A number of layers is no size.
        stated = re.sub(r'\([^)]*\)|with [0-9]+ layers', '', r['parameters_millions'])
        found = [Decimal(x) for x in re.findall(r'[0-9]+(?:\.[0-9]+)?', stated)]
        require(bool(found) == (r['parameters_millions'] != '-'), 'Invalid size of the model of study ' + no)
        sizes += found

    def having(field, value):
        return part(sum(r[field] == value for r in rows.values()), len(rows))

    return {'parameters stated': part(sum(r['parameters_millions'] != '-' for r in rows.values()), len(rows)),
            'smallest and largest in millions': [float(f(sizes)) for f in (min, max)] if sizes else None,
            'full pretraining time stated': having('time_covers', 'all'),
            'public link to code': part(sum(r['code_link'].startswith('https') for r in rows.values()), len(rows)),
            'code announced': having('code_link', 'announced'), 'public weights mentioned in the report': having('weights_mentioned', 'yes'),
            'public weights known': having('public_weights', 'yes')}


def taxonomy(rows):
    return {field + ': ' + label: eras(rows, lambda s: not s['choices'][field].isdisjoint(codes))
            for field, group in CHOICES.items() for label, codes in group.items()}


def study_tables(S):
    rows = list(S.values())
    venue = {t: [s for s in rows if s['venue_group'] == t] for t in VENUES}
    searches = {name: periods([s for s in rows if s['search'] == name]) for name in SEARCH}
    searches['first search'] = searches['first']
    searches['added later'] = periods([s for s in rows if s['search'] != 'first'])
    tests = {t: sum(t in s['tests'] for s in rows) for t in TESTS}
    counts = {**tests, 'none of T1 to T4': sum(not (s['tests'] - {'T5'}) for s in rows),
              'none of T1 to T5': sum(not s['tests'] for s in rows),
              'full and frozen': sum({'full fine-tuning', 'frozen encoder'} <= s['codes']['use'] for s in rows),
              'updates and T4': sum('T4' in s['tests'] and 'updates with new data' in s['codes']['use'] for s in rows)}
    excluded = read('excluded', 'search first_seen reason')
    require(all(valid_route(r) and re.fullmatch('E[1-8]', r['reason']) for r in excluded),
            'Invalid search or exclusion code')
    return {
        'study counts': {'studies': len(rows), **counts, 'years': Counter(s['year'] for s in rows),
                         'text input': Counter(s['text'] for s in rows),
                         'updates': Counter(s['update'] for s in rows),
                         'partition': Counter(s['partition'] for s in rows),
                         'performance and demand': {k: sum(s['subtask'] == k for s in rows) for k in SUBTASKS},
                         'split codes': Counter(x for s in rows for x in s['split'].split('; ')),
                         'excluded': Counter(r['reason'] for r in excluded),
                         'included by search': Counter(r['search'] for r in rows),
                         'included by first discovery': Counter(r['first_seen'] for r in rows),
                         'excluded by first discovery': Counter(r['first_seen'] for r in excluded),
                         'excluded by search': Counter(r['search'] for r in excluded)},
        'taxonomy': taxonomy(rows), 'main task': {t: eras(rows, lambda s: s['task_main'] == t) for t in DOWNSTREAM},
        'shares by period': periods(rows),
        'shares by venue': {t: shares(q) for t, q in venue.items()},
        'shares by venue and period': {t: periods(q, {'2015-2023': (2015, 2023), '2024-2027': (2024, 2027)})
                                      for t, q in venue.items()},
        'shares by search': searches,
        'shares by family': {t: shares([s for s in rows if s['family'] == t]) for t in FAMILIES},
    }


def coupling(S):
    landmarks = index(read('landmarks', 'study'))
    require(landmarks.keys() <= S.keys(), 'Unknown landmark study')

    def pairs(eligible):
        vectors = [tuple(s['codes'][k] - {UNKNOWN} for k in COMPONENTS) for s in eligible]
        full = [v for v in vectors if all(v)]
        freq = Counter(sum(a != b for a, b in zip(x, y)) for x, y in combinations(full, 2))
        n = sum(freq.values())
        return {'studies': len(full), 'pairs': n, 'differ in one': freq[1], 'percent': pct(freq[1], n),
                'differ in': {str(k): [freq[k], pct(freq[k], n)] for k in range(6)}}

    def cross(a, b):
        result = {}
        for code in CODES[a]:
            sample = [s for s in S.values() if code in s['codes'][a]]
            if code != UNKNOWN and sample:
                counts = Counter(x for s in sample for x in s['codes'][b])
                result[code] = {'studies': len(sample), **{
                    x: [counts[x], pct(counts[x], len(sample))] for x in CODES[b] if x != UNKNOWN}}
        return result

    return {'all': pairs(S.values()), 'landmark models': pairs(S[n] for n in landmarks),
            'landmarks listed': len(landmarks),
            'objective x input': cross('objective', 'input'), 'objective x use': cross('objective', 'use'),
            'objective x unit': cross('objective', 'unit'), 'input x objective': cross('input', 'objective')}


def corpora(S):
    years = index(read('dataset_years', 'family', 'reference_year alternative_year'), 'family')
    records = index(read('corpora', 'study names year', 'known newest_reference_year alternative_year'))
    require(records.keys() <= S.keys(), 'Unlinked corpus')
    counts = Counter()
    ages = {}
    for family, dates in years.items():
        require(all(not dates[k] or re.fullmatch('[0-9]{4}', dates[k])
                    for k in ('reference_year', 'alternative_year'))
                and (dates['reference_year'] or not dates['alternative_year']), 'Invalid dates for ' + family)
    for no, s in S.items():
        if no not in records:
            continue
        r = records[no]
        known = r['known'].split('; ') if r['known'] else []
        require(s['year'] == r['year'] and s['corpus'] != UNKNOWN and len(known) == len(set(known))
                and set(known) <= years.keys(), 'Invalid corpus for study ' + no)
        counts.update(known)
        dates = [years[x] for x in known if years[x]['reference_year']]
        latest = max((d['reference_year'] for d in dates), default='')
        alt = max((d['alternative_year'] or d['reference_year'] for d in dates), default='')
        require((latest, alt) == (r['newest_reference_year'], r['alternative_year'])
                and max(latest, alt) <= r['year'], 'Invalid reference year for ' + no)
        if dates:
            year = int(s['year'])
            ages[no] = (year, year-int(latest), year-int(alt))

    def distribution(i):
        result = {}
        for label, (lo, hi) in LAG_PERIODS.items():
            sample = [v[i] for v in ages.values() if lo <= v[0] <= hi]
            old = sum(n >= 5 for n in sample)
            result[label] = {'studies': len(sample), 'median years': median(sample) if sample else None,
                             'at least 5 years': [old, pct(old, len(sample))]}
        return result

    return {'studies with a known corpus relation': sum(s['corpus'] != UNKNOWN for s in S.values()),
            'studies describing a source': len(records), 'count': dict(counts.most_common()),
            'any tracked family': sum(bool(r['known']) for r in records.values()),
            'reference lag': distribution(1), 'alternative lag': distribution(2),
            'affected dates': sum(a != b for _, a, b in ages.values()),
            'datasets for a test after a change': {k: sum(bool(re.search(p, r['names'], re.I)) for r in records.values()) for k, p in CHANGED.items()}}


def context(S):
    eligible = {n for n, s in S.items() if s['unit'] in ('host', 'graph', 'window')
                or 'host and flow relations' in s['codes']['input']}
    rows = index(read('context', 'study unit mixed no_context random_context inference_cost'), expected=eligible)
    for n, r in rows.items():
        require(all(r[k] == S[n][k] for k in ('unit', 'inference_cost'))
                and r['mixed'] in ('yes', 'no', UNKNOWN) and r['no_context'] in ('yes', 'partial', 'no')
                and r['random_context'] in ('yes', 'no'), 'Invalid context ' + n)
    return {'studies': len(rows), 'mixing': Counter(r['mixed'] for r in rows.values()),
            'no-context comparison': Counter(r['no_context'] for r in rows.values()),
            'random-context control': sum(r['random_context'] == 'yes' for r in rows.values()),
            'inference cost reported': sum(r['inference_cost'] == 'yes' for r in rows.values())}


def timing(S, classical):
    both = {n for n, s in S.items() if s['classical_cost'] == 'yes'}
    timed = index(read('timing', 'study presentation'), expected=both)
    require(all(r['presentation'] in ('plot', 'values') for r in timed.values()), 'Invalid timing format')
    inference = [s for s in S.values() if s['inference_cost'] == 'yes']
    return {'inference cost': len(inference), 'with a classical model': sum(s['classical_model'] == 'yes' for s in inference),
            'timed both': len(timed), 'with classical score pairs': len(both & {r['study'] for r in classical}),
            'presentation': Counter(r['presentation'] for r in timed.values())}


def by_study(rows, field):
    groups = defaultdict(list)
    for r in rows:
        if r[field] is not None:
            groups[r['study']].append(r[field])
    return groups


def draws(groups):
    rng = random.Random(SEED)
    studies = [groups[key] for key in sorted(groups)]
    if studies:
        for _ in range(DRAWS):
            yield [x for group in rng.choices(studies, k=len(studies)) for x in group]


@lru_cache(maxsize=8)
def multiplicities(n):
    """How often each of n studies occurs in every draw of draws(). This depends on their number alone."""
    rng, result = random.Random(SEED), []
    for _ in range(DRAWS):
        times = [0]*n
        for i in rng.choices(range(n), k=n):
            times[i] += 1
        result.append(times)
    return result


def bounds(values):
    ordered = sorted(x for x in values if x is not None)
    n = len(ordered)
    if n:
        return [ordered[n // 40], ordered[39 * n // 40]]


def rounded(values, digits=1):
    return [display(x, digits) for x in values] if values else None


def median_interval(groups):
    # Repeated observations from one paper cannot supply between-study variation.
    if len(groups) < 2:
        return None
    # The scores are sorted once. A draw only changes how often each of them counts.
    pairs = sorted((x, i) for i, key in enumerate(sorted(groups)) for x in groups[key])
    owners, medians = [i for _, i in pairs], []
    for times in multiplicities(len(groups)):
        reached = list(accumulate(map(times.__getitem__, owners)))
        low, high = (bisect_right(reached, k) for k in ((reached[-1]-1)//2, reached[-1]//2))
        medians.append((pairs[low][0] + pairs[high][0]) / 2)
    return bounds(medians)


def quartiles(values):
    if not values:
        return None
    return rounded(quantiles(values, n=4, method='inclusive') if len(values) > 1 else list(values)*3)


def centered(values):
    """Twice the centered midrank, including all tied copies in the draw."""
    freq = Counter(values)
    offset = -len(values)
    rank = {}
    for x in sorted(freq):
        rank[x] = offset + freq[x]
        offset += 2 * freq[x]
    return [rank[x] for x in values]


def correlation(a, b):
    norm = sqrt(sum(x*x for x in a) * sum(x*x for x in b))
    return sum(x*y for x, y in zip(a, b)) / norm if norm else None


def residual(rows):
    every, rows = rows, [r for r in rows if r['R'] is not None]
    if not rows:
        return None
    shares = by_study(rows, 'R')

    def association(sample, field):
        """Rank correlation with the score of the reference, and its interval over studies."""
        # Encode score order once, then compute new midranks within every draw.
        order = [{v: i for i, v in enumerate(sorted({r[k] for r in sample}))} for k in ('b', field)]
        groups = defaultdict(list)
        for r in sample:
            groups[r['study']].append((order[0][r['b']], order[1][r[field]]))

        def rho(pairs):
            return correlation(*map(centered, zip(*pairs)))
        point = rho([v for group in groups.values() for v in group])
        return [display(point, 2), rounded(bounds([rho(draw) for draw in draws(groups)]), 2) if len(groups) > 1 else None]

    # The bands filter after the draw of all studies with a share.
    groups, intervals = defaultdict(list), defaultdict(list)
    for r in rows:
        groups[r['study']].append((r['band'], r['R']))
    for draw in draws(groups):
        bands = defaultdict(list)
        for band, share in draw:
            bands[band].append(share)
        for band, sample in bands.items():
            intervals[band].append(median(sample))
    return {'comparisons': len(every), 'studies': len({r['study'] for r in every}), 'shares': len(rows),
            'quartiles of the share': quartiles([r['R'] for r in rows]),
            'quartiles over studies': quartiles([median(v) for v in shares.values()]),
            'median share, 95% interval': rounded(median_interval(shares), 2),
            'spearman reference and gain': association(every, 'd'), 'spearman reference and share': association(rows, 'R'),
            'median share by band, 95% interval': {
                b: (rounded(bounds(intervals[b]), 2) if len({r['study'] for r in rows if r['band'] == b}) > 1 else None)
                for b in BANDS}}


def summary(rows, field='d'):
    values = [r[field] for r in rows]
    groups = by_study(rows, field)
    mid = median(values)
    study_mid = median(median(v) for v in groups.values())
    return {'comparisons': len(values), 'studies': len(groups),
            'wins': sum(x > 0 for x in values), 'ties': values.count(0), 'losses': sum(x < 0 for x in values),
            'studies with loss': sum(min(v) < 0 for v in groups.values()),
            'median': display(mid), 'median of study medians': display(study_mid),
            'median (2 decimals)': display(mid, 2), 'by study (2 decimals)': display(study_mid, 2)}


def gain(rows, intervals=None):
    if not rows:
        return None
    d = summary(rows)
    q = [r for r in rows if r['R'] is not None]
    share = summary(q, 'R') if q else {}
    result = {'comparisons': len(rows), 'studies': d['studies'], 'shares': len(q),
              'G': d['median'], 'R': share.get('median'),
              'G, one median per study': d['median of study medians'],
              'R, one median per study': share.get('median of study medians'),
              **{k: d[k] for k in ('wins', 'ties', 'losses', 'studies with loss')},
              'at most 1 point': sum(r['d'] <= 1 for r in rows),
              'median reference': display(median(r['b'] for r in rows)),
              'quartiles of R': quartiles([r['R'] for r in q])}
    for label, key, stats in (('G', 'd', d), ('R', 'R', share)):
        if intervals is not None:
            result[label + ' (2 decimals)'] = stats.get('median (2 decimals)')
            result[label + ', by study (2 decimals)'] = stats.get('by study (2 decimals)')
        if intervals:
            ci = median_interval(by_study(rows, key))
            result[label + ', interval'] = rounded(ci)
            result[label + ', interval (2 decimals)'] = rounded(ci, 2)
    return result


def gain_tables(G, full=True):
    matched = [r for r in G if r['same_training'] == 'yes']
    none = [r for r in matched if r['left'] == 'none']
    # Every group holds all of its pairs. gain() leaves a reference of 100, which has no share, out of the share and its interval alone.
    splits = {k: [r for r in G if r['paper']['partition'] == k] for k in SPLITS}
    splits['by time without an observation partition'] = [
        r for r in splits[SPLITS[1]] if 'by time' in r['paper']['codes']['split']]
    splits['group, time or network with same training'] = [
        r for r in splits[SPLITS[1]] if r['same_training'] == 'yes']
    subsets = {
        'all': G, 'without single-class references': [r for r in G if not r['single']],
        'same training': matched, 'direct': [r for r in matched if r['direct']],
        'same training without single-class': [r for r in matched if not r['single']],
        NONE: none, START: [r for r in none if r['start'] == 'yes'],
        TUNED: [r for r in none if r['paper']['codes']['use'] == {'full fine-tuning'}],
        'different': [r for r in G if r['same_training'] == 'no'],
        'unclear': [r for r in G if r['same_training'] == 'unclear'],
        'matched F1': [r for r in matched if 'F1' in r['metric']],
        'matched accuracy': [r for r in matched if r['metric'] == 'accuracy'],
        'F1-score': [r for r in G if 'F1' in r['metric']],
        'accuracy': [r for r in G if r['metric'] == 'accuracy'],
        'reference at least 98': [r for r in G if r['b'] >= 98],
        'first search': [r for r in G if r['paper']['search'] == 'first'],
        'later searches': [r for r in G if r['paper']['search'] != 'first'],
        'venue publications': [r for r in G if r['paper']['venue_group'] in VENUES[:2]],
        **{v: [r for r in G if r['paper']['venue_group'] == v] for v in VENUES},
        **{'task: ' + t: [r for r in G if r['task_group'] == t] for t in TASKS},
        **{'family: ' + f: [r for r in G if r['paper']['family'] == f] for f in FAMILIES},
        **{'split: ' + k: rows for k, rows in splits.items()},
    }
    if not full:
        return {k: {'all': gain(subsets[k], False)} for k in ('all', 'same training', 'direct', NONE, START)}
    result = {}
    for name, q in subsets.items():
        result[name] = {'all': gain(q, True), **{b: gain([r for r in q if r['band'] == b]) for b in BANDS}}
    overall = residual(G)
    if overall:
        result['quartiles of R'] = overall['quartiles of the share']
        result['Spearman correlation with the score of the reference'] = {
            label + suffix: overall['spearman reference and ' + k][i]
            for label, k in (('G', 'gain'), ('R', 'share')) for i, suffix in enumerate(('', ', interval'))}
    result['residual'] = {'all': overall, 'same training': residual(matched)}
    result['architecture by training'] = {
        a: Counter(r['axes']['training'] for r in G if r['axes']['architecture'] == a)
        for a in ('explicit', 'inferred', 'different', 'unclear')}
    result['pretraining left'] = {
        flag: Counter(r['left'] for r in G if r['same_training'] == flag) for flag in ('yes', 'no', 'unclear')}
    components = {}
    for field in COMPONENTS:
        components[field] = {}
        for code in CODES[field]:
            q = [r for r in G if code in r['paper']['codes'][field]]
            if code != UNKNOWN and len({r['study'] for r in q}) >= 5:
                item = gain(q)
                item['quartiles of study shares'] = quartiles([median(v) for v in by_study(q, 'R').values()])
                components[field][code] = item
    result['by component'] = components
    grouped = defaultdict(list)
    for r in G:
        if r['R'] is not None:      # the direction of the share needs two shares
            grouped[r['study']].append(r)
    signs = Counter()
    for group in grouped.values():
        for a, b in combinations(group, 2):
            product = (a['b']-b['b']) * (a['R']-b['R'])
            signs['ties' if not product else 'higher reference, higher share' if product > 0
                  else 'higher reference, lower share'] += 1
    result['pairs inside a study'] = signs
    return result


def margin(rows, label):
    if not rows:
        return None
    result = summary(rows)
    ci = median_interval(by_study(rows, 'd'))
    values = [r['d'] for r in rows]
    result.update({'interval': rounded(ci), 'interval (2 decimals)': rounded(ci, 2),
                   label + ' ahead': result['losses'], 'quartiles': quartiles(values),
                   'range': [float(min(values)), float(max(values))]})
    return result


def contrast(grouped):
    """Difference between two medians in the same resample of studies. Each value comes with True for the first group."""
    def gap(draw):
        first, second = ([x for label, x in draw if label is side] for side in (True, False))
        if first and second:
            return median(first) - median(second)

    all_pairs = [pair for group in grouped.values() for pair in group]
    samples = [x for draw in draws(grouped) if (x := gap(draw)) is not None]
    return {'comparisons': len(all_pairs), 'studies': len(grouped), 'valid draws': len(samples),
            'difference': display(gap(all_pairs), 2), 'interval': rounded(bounds(samples), 2) if len(grouped) > 1 else None}


def difference(rows):
    """Median lead over classical models with other inputs minus the median with the same inputs."""
    grouped = defaultdict(list)
    for r in rows:
        if r['fields'] in ('same', 'other'):
            grouped[r['study']].append((r['fields'] == 'other', r['d']))
    return contrast(grouped)


def classical(listed, full=True):
    rows = [r for r in listed if r['d'] is not None]
    def margins(q):
        return {k: margin([r for r in q if r['fields'] == k], 'classical model') for k in FIELDS}

    if not full:
        return {'all': margins(rows)}
    # A fixed screen on the names of the methods. It makes no inference about labels.
    detectors = {'isolation forest', 'isolation forest (raw features)', 'if', 'lof',
                 'pca', 'hbos', 'cblof', 'hypervision',
                 'hypervision [18]', 'hypervision (graph clustering)', 'graph with dbscan',
                 'k-means', 'k-means (raw bpp)', 'k-means on textual features', 'ocsvm',
                 'one-class svm', 'svdd (one-class)', 'diff-rf', 'var-mahalanobis'}

    def sequence(r):
        return bool(r['paper']['codes']['input'] & {'raw bytes', 'packet sequences'})

    subsets = {
        'all': rows, 'raw bytes or packet sequences': [r for r in rows if sequence(r)],
        'other inputs': [r for r in rows if not sequence(r)],
        'packet-sequence family': [r for r in rows if r['paper']['family'] == 'packet sequences'],
        'excluding named intrusion datasets': [r for r in rows if r['intrusion_benchmark'] == 'no'],
        'excluding named detectors': [r for r in rows if r['classical_model'].casefold() not in detectors],
    }
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r['study']][r['fields']].append(r['d'])
    return {'listed comparisons': len(listed), 'listed studies': len({r['study'] for r in listed}),
            'native units': Counter(r['better'] for r in listed if r['d'] is None),
            'lower better in percent': sum(r['better'] == 'lower' for r in rows),
            'percentage comparisons': margin(rows, 'classical model'),
            **{name: margins(q) for name, q in subsets.items()},
            'other minus same': difference(rows),
            'studies with both relations': {
                n: [display(median(v[k]), 2) for k in FIELDS[:2]] for n, v in groups.items()
                if 'same' in v and 'other' in v}}


def frozen(rows):
    controls = [r for r in rows if r['scratch']]
    low = [r for r in controls if r['fixed'] < 0]
    gains = [r['tuned'] for r in low]
    paired = {'comparisons': len(controls), 'studies': len({r['study'] for r in controls}),
              'frozen encoder below it': len(low), 'studies of these cases': len({r['study'] for r in low}),
              'full fine-tuning above it in these cases': sum(x > 0 for x in gains),
              'median gain in these cases': display(median(gains)) if gains else None,
              'full below reference': sum(r['tuned'] < 0 for r in controls),
              'gain of full': rounded([min(gains), median(gains), max(gains)]) if gains else None}
    conditions = sorted({r['condition'] for r in rows})
    subsets = {'reference': controls, 'none': [r for r in controls if r['none']],
               'explicit start': [r for r in controls if r['explicit']]}
    return {'all': margin(rows, 'frozen encoder'),
            **{k: margin([r for r in rows if r['condition'] == k], 'frozen encoder') for k in conditions},
            'with a reference model': paired,
            'third arm': {label + ' vs ' + k: summary(q, field) if q else None
                          for k, q in subsets.items() for label, field in (('Fixed', 'fixed'), ('Full', 'tuned'))}}


def score_counts(g, c, f):
    """Count score occurrences and the recorded F1 checks, including third arms."""
    roles = {'C': ('pretrained', 'classical'), 'G': ('with_pretraining', 'from_scratch'),
             'F': ('full', 'frozen', 'scratch')}
    occurrences = [(r, str(i), field) for r in [*c, *g.values(), *f]
                   for i, field in enumerate(roles[r['key'][0]], 1) if r[field]]
    f1 = [(r, arm, field) for r, arm, field in occurrences if 'F1' in r['metric']]
    cells = read('f1_values', 'key study dataset metric arm role score_pct aggregation common_weights')
    require(len(cells) == len(f1), 'Missing or extra F1 values')
    violations = []
    for cell, (p, arm, field) in zip(cells, f1):
        require(all(cell[k] == p[k] for k in ('key', 'study', 'dataset', 'metric'))
                and cell['arm'] == arm and cell['role'] == field
                and number(cell['score_pct']) == number(p[field]), 'Inconsistent F1 arm ' + p['key'])
        basis = cell['aggregation']
        code = cell['common_weights']
        require(basis in ('common', 'conditional', 'missing', 'mixed', 'likely mixed', 'graph mean')
                and (code in ('compatible', 'above', 'below') if basis in ('common', 'conditional') else code == '-'),
                'Invalid F1 codes ' + p['key'])
        if code in ('above', 'below'):
            violations.append(cell)
    failed = {r['key'] for r in violations}
    return {'comparisons': len(g)+len(c)+len(f), 'scores': len(occurrences), 'F1 scores': len(cells),
            'aggregation': Counter(r['aggregation'] for r in cells),
            'common weight violations': Counter(r['aggregation'] for r in violations),
            'pairs with violations': Counter(k[0] for k in sorted(failed)),
            'studies with violations': len({r['study'] for r in violations})}


def unique(items):
    require(len(dict(items)) == len(items), 'Duplicate JSON field')
    return dict(items)


def shifts(S, g):
    path = HERE / 'shift_gain.json'
    require(not path.is_symlink(), 'Expected a local shift file')
    records = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique,
                         parse_constant=lambda x: number(x))
    require(isinstance(records, list), 'Expected a list of T5 records')
    entries = index(records, expected={n for n, s in S.items() if s['T5'] == 'yes'})
    by_number = {}
    links = set()
    for no, r in entries.items():
        counts, metrics, series = Counter(), defaultdict(set), defaultdict(list)
        cells, seen, leads = set(), set(), []
        require(isinstance(r['scores'], list) and all(r[k].strip() for k in ('condition', 'place', 'qualification')),
                'Invalid T5 record ' + no)
        for pair in r['scores']:
            key, role, tag = pair['key'], pair['role'], pair['series']
            metric = pair['metric'], pair['score_scale'], pair['better']
            identity = (pair['condition'], role, tag, metric)
            require(identity not in seen and role in ('original', 'changed')
                    and metric[1] in ('percent', 'native') and metric[2] in ('higher', 'lower')
                    and all(pair[k].strip() for k in ('place', 'condition', 'metric')),
                    'Invalid T5 comparison ' + no)
            seen.add(identity)
            a, b = (number(pair[k], metric[1] == 'percent') for k in ('with_pretraining', 'reference'))
            lead = a-b if metric[2] == 'higher' else b-a
            cell = tuple(' '.join(pair[k].casefold().split()) for k in ('condition', 'metric', 'place')), a, b
            require(cell not in cells and lead == number(pair['lead'], False), 'Duplicate or incorrect T5 pair ' + no)
            cells.add(cell)
            if key:
                require(key not in links and key in g and g[key]['study'] == no
                        and metric == (g[key]['metric'], 'percent', 'higher') and g[key]['b'] == b
                        and g[key]['d'] == lead, 'Incorrect or reused T5 link ' + key)
                links.add(key)
            if tag:
                series[tag].append((role, metric))
            counts[role] += 1
            metrics[role].add(metric)
            leads.append(float(lead))
        for name, pairs in series.items():
            require(len(pairs) > 1 and sum(role == 'original' for role, _ in pairs) == 1
                    and len({m for _, m in pairs}) == 1, 'Unpaired or mixed T5 series ' + name)
        for tag in (x for field in ('main_series', 'altered_series') for x in r.get(field, '-').split('; ') if x != '-'):
            main = [p for p in r['scores'] if p['series'] == tag]
            require(len({p['role'] for p in main}) == 2 and
                    all((p['score_scale'], p['better']) == ('percent', 'higher') for p in main),
                    'Invalid printed series for study ' + no)
        target = r['repeat_of']
        require(not counts or 'unpaired' not in r, 'T5 scores marked as unavailable ' + no)
        if target != '-':
            require(not counts and target in entries and entries[target]['scores']
                    and entries[target]['condition'] == r['condition'], 'Invalid T5 repeat ' + no)
            status = 'Also in ' + target
        elif not counts:
            kind = r.get('unpaired', 'plot')
            if kind == 'class':
                require('class' in r['qualification'].lower() and 'Table' in r['place'],
                        'Missing class-level T5 source ' + no)
                status = 'By class'
            else:
                require(kind == 'plot' and 'Fig' in r['place'], 'Missing T5 plot ' + no)
                status = 'Plot only'
        elif not counts['original']:
            status = 'Changed only'
        elif series:
            status = 'Both'
        else:
            require(counts['changed'] and not (metrics['original'] & metrics['changed']),
                    'Unpaired T5 measures ' + no)
            status = 'Two metrics'
        by_number[no] = {'original': counts['original'], 'changed': counts['changed'],
                         'status': status, 'leads in source order': leads}
    items = by_number.values()
    return {'studies': len(entries), 'with scores': sum(bool(x['leads in source order']) for x in items),
            'both conditions': sum(bool(x['original'] and x['changed']) for x in items),
            'shared measure': sum(x['status'] == 'Both' for x in items),
            'original': sum(x['original'] for x in items), 'changed': sum(x['changed'] for x in items),
            'plot only': sum(x['status'] == 'Plot only' for x in items),
            'by class': sum(x['status'] == 'By class' for x in items),
            'repeats': sum(x['status'].startswith('Also in ') for x in items),
            'gain links': len(links), 'by study': by_number}, entries


def elsewhere(studies):
    """Studies that pretrain on task data alone, and how many of them also test on another dataset or network."""
    alone = [s for s in studies if s['corpus'] == 'task data']
    return part(sum('other dataset or network' in s['codes']['split'] for s in alone), len(alone))


def effect(rows, interval=False):
    """Median gain in points and median share of the gap in percent, with the counts of wins and losses."""
    shared = [r for r in rows if r['R'] is not None]
    result = {'pairs': len(rows), 'studies': len({r['study'] for r in rows}),
              'higher': sum(r['d'] > 0 for r in rows), 'equal': sum(r['d'] == 0 for r in rows),
              'lower': sum(r['d'] < 0 for r in rows),
              'gain': display(median(r['d'] for r in rows), 2) if rows else None,
              'share': display(median(r['R'] for r in shared), 2) if shared else None}
    if interval:
        result['interval'] = rounded(median_interval(by_study(rows, 'R')), 2)
    return result


def group(rows):
    """One row of the figure with the groups of matched pairs."""
    result = effect(rows, True)
    return {**{k: result[k] for k in ('pairs', 'studies', 'share', 'interval', 'gain')},
            'gain interval': rounded(median_interval(by_study(rows, 'd')), 2),
            'reference': display(median(r['b'] for r in rows)) if rows else None, 'lower': result['lower']}


INPUTS = ('bytes alone', 'bytes and other inputs', 'packet sequences', 'flow statistics')


def members(rows):
    """The groups of matched pairs. They overlap. A study without a described corpus enters none of the three groups by
    corpus. In the last four groups by input, a study counts under the first of its inputs in the order of the article."""
    def studies(test):
        return [r for r in rows if test(r['paper'])]

    def repeated(s):
        return s['repeated_runs'] == 'yes'

    def held_out(s):
        return not s['codes']['split'].isdisjoint(HOLDOUT)

    def raw(s):
        return s['family'] == 'raw bytes'

    def first(s):
        found = s['codes']['input']
        if 'raw bytes' in found:
            return INPUTS[len(found) > 1]
        return next((k for k in INPUTS[2:] if k in found), None)

    return {
        'all matched pairs': rows,
        'both models described': [r for r in rows if r['direct']],
        'repeated runs': studies(repeated),
        'single run': studies(lambda s: not repeated(s)),
        'new group, period, or network': studies(held_out),
        'other splits': studies(lambda s: not held_out(s)),
        **{'reference ' + b: [r for r in rows if r['band'] == b] for b in BANDS},
        **{'corpus: ' + c: studies(lambda s: s['corpus'] == c) for c in CODES['corpus'][:-1]},
        'raw bytes': studies(raw), 'other inputs': studies(lambda s: not raw(s)),
        'random start stated': [r for r in rows if r['left'] == 'none' and r['start'] == 'yes'],
        **{k: studies(lambda s: first(s) == k) for k in INPUTS},
        **{'task: ' + t: studies(lambda s: s['task_main'] == t)
           for t in ('applications and services', 'intrusions and malware', 'website visits', 'devices, hosts and domains',
                     'performance and demand')},
        'F1 score': [r for r in rows if 'F1' in r['metric']], 'other measures': [r for r in rows if 'F1' not in r['metric']],
        # A study with both objectives counts in both groups.
        **{'objective: ' + o: studies(lambda s: o in s['codes']['objective']) for o in ('masked modeling', 'contrastive learning')},
        **{'use: ' + u: studies(lambda s: u in s['codes']['use']) for u in ('full fine-tuning', 'frozen encoder')}}


def group_differences(groups):
    """Differences between the median shares of two groups. Each draw takes the studies of both groups together."""
    result = {}
    for a, b in (('single run', 'repeated runs'), ('other splits', 'new group, period, or network'),
                 ('first round', 'later rounds'),
                 ('corpus: both', 'corpus: task data'), ('bytes alone', 'packet sequences'),
                 ('bytes alone', 'flow statistics'), ('packet sequences', 'flow statistics')):
        pooled = defaultdict(list)
        for name in (a, b):
            for study, values in by_study(groups[name], 'R').items():
                pooled[study] += [(name == a, x) for x in values]
        result[f'{a} minus {b}'] = {k: v for k, v in contrast(pooled).items() if k in ('studies', 'difference', 'interval')}
    return result


def lead_before(rows):
    """Median part of the lead over the classical model that the reference already has, where the pretrained model leads."""
    ahead = [{'study': r['study'], 'part': 100*(r['reference']-r['classical'])/(r['pretrained']-r['classical'])}
             for r in rows if r['pretrained'] > r['classical']]
    return {'tests': len(rows), 'studies': len({r['study'] for r in rows}), 'tests with a lead': len(ahead),
            'median part': display(median(r['part'] for r in ahead), 2) if ahead else None,
            'interval': rounded(median_interval(by_study(ahead, 'part')), 2)}


def lead(rows, interval=False):
    """Lead of the pretrained over the classical model."""
    result = {'pairs': len(rows), 'studies': len({r['study'] for r in rows}),
              'median lead': display(median(r['d'] for r in rows), 2) if rows else None,
              'behind': sum(r['d'] < 0 for r in rows)}
    if interval:
        result['interval'] = rounded(median_interval(by_study(rows, 'd')), 2)
    return result


def lead_in_gap(rows):
    """The lead as a share of the gap that the classical model leaves. A classical model at 100 percent leaves none."""
    scores = [(r['study'], r['d'], number(r['classical'])) for r in rows]
    shares = defaultdict(list)
    for no, d, classical in scores:
        if classical < 100:
            shares[no].append(100*d/(100-classical))
    values = [x for v in shares.values() for x in v]
    return {'median classical score': display(median(x for *_, x in scores)), 'pairs below 100': len(values), 'studies below 100': len(shares),
            'share of the gap': display(median(values)), 'interval of the share': rounded(median_interval(shares))}


def between(rows):
    """Three models on one test. The shares divide by the gap that the earlier model leaves."""
    def middle(a, b):
        return display(median(r[a]-r[b] for r in rows), 2)

    def closed(a, b):
        return display(median(100*(r[a]-r[b])/(100-r[b]) for r in rows if r[b] < 100), 2)

    def resampled(a, b):
        shares = [{'study': r['study'], 'share': 100*(r[a]-r[b])/(100-r[b]) if r[b] < 100 else None} for r in rows]
        return rounded(median_interval(by_study(shares, 'share')), 2)

    if not rows:
        return {'tests': 0}
    ahead = defaultdict(list)
    for r in rows:
        ahead[r['study']].append(r['reference'] > r['classical'])
    return {'tests': len(rows), 'studies': len(ahead), 'reference above classical': sum(map(sum, ahead.values())),
            'studies where it is above in most tests': sum(2*sum(v) > len(v) for v in ahead.values()),
            'pretrained minus classical': middle('pretrained', 'classical'),
            'reference minus classical': middle('reference', 'classical'),
            'pretrained minus reference': middle('pretrained', 'reference'),
            'share closed by the reference': closed('reference', 'classical'),
            'share closed by the reference, interval': resampled('reference', 'classical'),
            'share closed by pretraining': closed('pretrained', 'reference'),
            'share closed by pretraining, interval': resampled('pretrained', 'reference')}


def directions(rows, field):
    """Sign of the rank correlation with the reference score in each study of four or more pairs."""
    groups = defaultdict(list)
    for r in rows:
        groups[r['study']].append(r)
    signs = []
    for group in groups.values():
        if len(group) >= 4:
            b, y = (centered([r[k] for r in group if r[field] is not None]) for k in ('b', field))
            signs.append(sum(u*v for u, v in zip(b, y)))
    return {'studies': len(signs), 'rises': sum(x > 0 for x in signs), 'falls': sum(x < 0 for x in signs)}


def predictions(rows):
    """Predict each pretrained score from its reference and the results on other datasets."""
    rows = [r for r in rows if r['R'] is not None]
    errors, used = defaultdict(list), set()
    for r in rows:
        own = [q for q in rows if q['study'] == r['study'] and q['dataset'] != r['dataset']]
        if own:
            used.add(r['study'])
            others = [q['R'] for q in rows if q['study'] != r['study']]
            room = (100-r['b'])/100
            for label, gain in (('error with the same study', median(q['R'] for q in own)*room),
                                ('error with all other studies', median(others)*room if others else None),
                                ('error with the points of the same study', median(q['d'] for q in own)),
                                ('error without any gain', 0)):
                if gain is not None:
                    errors[label].append(abs(gain-r['d']))
    return {'studies': len(used), 'pairs': len(errors['error without any gain']),
            **{label: display(median(v), 2) for label, v in errors.items()}}


def carried(table):
    """Predict the pretrained score after a change from the gain before it. A study with two series has two rows."""
    errors = defaultdict(list)
    for r in table.values():
        old, new = r['original'], r['changed']
        room = 100-new['reference']
        errors['error with the share before the change'].append(abs(new['lead']-old['share']*room/100))
        errors['error with the points before the change'].append(abs(new['lead']-old['lead']))
        errors['error without any gain'].append(abs(new['lead']))
    return {'studies': len({r['study'] for r in table.values()}), 'rows': len(table), **{k: display(median(v), 2) for k, v in errors.items()}}


def budgets(entries):
    """Lead under the original conditions per number of labels, for the series that vary only this number."""
    result = {}
    for no, entry in entries.items():
        for p in entry['scores']:
            found = re.fullmatch(r'(.*), ([0-9]+) labels', p['condition'])
            if p['role'] == 'original' and found:
                leads = result.setdefault(f'study {no}, {found[1].lower()}', {})
                leads[found[2] + ' labels'] = display(number(p['lead'], False))
    return result


def benchmark(rows, name):
    """Quartiles over studies on one public dataset. Names of mixtures and own traffic are left out."""
    groups, used = defaultdict(list), set()
    for r in rows:
        if name in r['benchmark'].split('; '):      # a mixture enters no quartile, but the pairs without this dataset lack it, too
            used.add(r['key'])
            if r['mixture'] == 'no':
                groups[r['study']].append(r)
    left = [r for r in rows if r['key'] not in used]
    return {'studies': len(groups), **{label: quartiles([median(number(r[k]) for r in q) for q in groups.values()])
            for label, k in (('reference', 'from_scratch'), ('pretrained', 'with_pretraining'))},
            'pairs without this dataset': effect(left, True), 'pairs without this dataset, bytes alone': effect(members(left)[INPUTS[0]])}


def conditions(entries, g, field='main_series'):
    """Mean scores of both models before and after a change, for each series that a table prints. The table in the
    article has the main series, another one the altered series."""
    result = {}
    for no, tag in [(no, tag) for no, entry in entries.items() for tag in entry.get(field, '-').split('; ')]:
        entry = entries[no]
        series = [p for p in entry['scores'] if p['series'] == tag != '-']
        if not series:
            continue
        # The match follows from the pairs of the series, or from all pairs of the study without a linked one.
        match = {g[p['key']]['same_training'] for p in series if p['key']} or {
            r['same_training'] for r in g.values() if r['study'] == no}
        row = {'study': no, 'series': tag, 'matched': match == {'yes'}}
        for role in ('original', 'changed'):
            scores = [[number(p[k]) for k in ('reference', 'with_pretraining')] for p in series if p['role'] == role]
            b, a = (sum(column)/len(scores) for column in zip(*scores))
            row[role] = {'reference': b, 'pretrained': a, 'lead': a-b, 'share': 100*(a-b)/(100-b) if b < 100 else None}
        result[no if tag == entry[field] else f'{no}, {tag}'] = row
    return result


def group_tables(G, C, tests):
    """Tables of further groups. A name can occur in several blocks of one table."""
    matched = [r for r in G if r['same_training'] == 'yes']
    raw = {'raw bytes': lambda r: r['paper']['family'] == 'raw bytes', 'other inputs': lambda r: r['paper']['family'] != 'raw bytes'}
    # The last blocks of the table by input count a study with bytes and relations under raw bytes, too.
    reads = {'raw bytes': lambda r: 'raw bytes' in r['paper']['codes']['input'],
             'other inputs': lambda r: 'raw bytes' not in r['paper']['codes']['input']}
    held = {'new group, period, or network': lambda r: not r['paper']['codes']['split'].isdisjoint(HOLDOUT),
            'other splits': lambda r: r['paper']['codes']['split'].isdisjoint(HOLDOUT)}
    runs = {'repeated runs': lambda r: r['paper']['repeated_runs'] == 'yes', 'single run': lambda r: r['paper']['repeated_runs'] != 'yes'}
    found = {'first round': lambda r: r['paper']['search'] == SEARCH[0], 'after the first round': lambda r: r['paper']['search'] != SEARCH[0]}

    def crossed(rows, first, second):
        return {f'{a}, {b}': [r for r in rows if x(r) and y(r)] for a, x in first.items() for b, y in second.items()}

    def spread(rows, field):
        return rounded(median_interval(by_study(rows, field)))

    def gap(rows):
        shares = [r['R'] for r in rows if r['R'] is not None]
        return {'pairs': len(rows), 'studies': len({r['study'] for r in rows}), 'share': display(median(shares)) if shares else None,
                'interval': spread(rows, 'R'), 'losses': sum(r['d'] < 0 for r in rows)}

    def full(rows):
        return {**gap(rows), 'reference': display(median(r['b'] for r in rows)) if rows else None,
                'gain': display(median(r['d'] for r in rows)) if rows else None, 'gain interval': spread(rows, 'd')}

    def margin_row(rows):
        return {'pairs': len(rows), 'studies': len({r['study'] for r in rows}), 'lead': display(median(r['d'] for r in rows)) if rows else None,
                'interval': spread(rows, 'd'), 'losses': sum(r['d'] < 0 for r in rows)}

    def column(rows):
        def middle(values):
            pairs = [(r['study'], x) for r, x in zip(rows, values) if x is not None]
            clusters = defaultdict(list)
            for study, x in pairs:
                clusters[study].append(x)
            return {'median': display(median(x for _, x in pairs)) if pairs else None, 'interval': rounded(median_interval(clusters))}

        def closed(high, low):
            return 100*(high-low)/(100-low) if low < 100 else None
        scores = [[r[k] for k in ('classical', 'reference', 'pretrained')] for r in rows]
        return {'tests': len(rows), 'studies': len({r['study'] for r in rows}), 'pretrained ahead': sum(a > c for c, b, a in scores),
                'reference ahead': sum(b > c for c, b, a in scores), 'lead of the pretrained model': middle([a-c for c, b, a in scores]),
                'lead of the reference': middle([b-c for c, b, a in scores]), 'gain': middle([a-b for c, b, a in scores]),
                'part before pretraining': middle([100*(b-c)/(a-c) if a > c else None for c, b, a in scores]),
                'gap closed by the reference': middle([closed(b, c) for c, b, a in scores]),
                'gap closed by pretraining': middle([closed(a, b) for c, b, a in scores])}

    parts = members(matched)
    corpora = {c: (lambda r, c=c: r['paper']['corpus'] == c) for c in CODES['corpus'][:-1]}
    tasks = {k: (lambda r, k=k: r['paper']['task_main'] == k) for k in ('applications and services', 'intrusions and malware')}
    percent = [r for r in C if r['d'] is not None]
    wide = [r for r in percent if not SEQUENCES.isdisjoint(r['paper']['codes']['input'])]
    rest = [r for r in percent if SEQUENCES.isdisjoint(r['paper']['codes']['input'])]
    trees = [r for r in rest if r['classical_kind'] == 'tree']
    records = [r for r in trees if flow_records(r['paper'])]
    packet = [t for t in tests if t['sequences']]
    return {
        'matched pairs': {k: full(q) for k, q in {
            **parts, 'without preprints and reports': [r for r in matched if r['paper']['venue_group'] != VENUES[-1]],
            **{k: [r for r in matched if f(r)] for k, f in found.items()}, **crossed(matched, raw, runs), **crossed(matched, raw, held)}.items()},
        'all pairs': {k: gap(q) for k, q in {
            **{k: [r for r in G if f(r)] for k, f in {**raw, **found}.items()}, **crossed(G, raw, held),
            **{f'{f}, {o}': [r for r in G if r['paper']['family'] == f and o in r['paper']['codes']['objective']]
               for f in ('raw bytes', 'packet sequences', 'flow statistics') for o in ('masked modeling', 'contrastive learning')}}.items()},
        'by input': {
            **{label: {k: gap([r for r in members(q)[k] if test(r)]) for k in INPUTS} for label, q, test in (
                ('repeated runs, matched pairs', matched, runs['repeated runs']),
                ('new group, period, or network, matched pairs', matched, held['new group, period, or network']),
                ('new group, period, or network, all pairs', G, held['new group, period, or network']))},
            'corpus, matched pairs': {k: gap(q) for k, q in crossed(matched, reads, corpora).items()},
            'main task, matched pairs': {k: gap(q) for k, q in crossed(matched, reads, tasks).items()}},
        'classical models': {k: margin_row(q) for k, q in {
            'bytes or packet sequences': wide, 'against a fingerprinting method': [r for r in wide if r['classical_kind'] == 'fingerprinting'],
            'against another classical model': [r for r in wide if r['classical_kind'] != 'fingerprinting'], 'other inputs': rest,
            'against a tree model': trees, 'against a tree model on the same features': [r for r in trees if r['fields'] == 'same'],
            'flow records against a tree model': records, 'on the same features': [r for r in records if r['fields'] == 'same'],
            'bytes or packet sequences, after the joint exclusion': [r for r in wide if r['clean']],
            'other inputs, after the joint exclusion': [r for r in rest if r['clean']]}.items()},
        'tests with three models': {k: column(q) for k, q in {
            'bytes or sequences': packet, 'fingerprinting': [t for t in packet if t['fingerprint']],
            'another method': [t for t in packet if not t['fingerprint']], 'other inputs': [t for t in tests if not t['sequences']]}.items()}}


def article(S, G, C, F, tests, entries, sources, facts):
    """The counts and medians that the article prints over the collection, by section."""
    rows = list(S.values())
    total = len(rows)

    def yes(*fields):
        return sum(all(s[k] == 'yes' for k in fields) for s in rows)

    def changed_sign(field):
        # Leads are compared as printed, with one decimal. Means of equal leads can differ beyond it.
        steps = [display(r['changed'][field])-display(r['original'][field]) for r in table.values()]
        return {'higher': sum(x > 0 for x in steps), 'equal': steps.count(0), 'lower': sum(x < 0 for x in steps)}

    matched = [r for r in G if r['same_training'] == 'yes']
    repeated = [r for r in matched if r['paper']['repeated_runs'] == 'yes']
    raw = [r for r in G if r['paper']['family'] == 'raw bytes']
    rest = [r for r in G if r['paper']['family'] != 'raw bytes']
    raw_studies = [s for s in rows if 'raw bytes' in s['codes']['input']]
    percent = [r for r in C if r['d'] is not None]
    sequences = [r for r in percent if not SEQUENCES.isdisjoint(r['paper']['codes']['input'])]
    others = [r for r in percent if SEQUENCES.isdisjoint(r['paper']['codes']['input'])]
    trees = [r for r in others if r['classical_kind'] == 'tree']
    records = [r for r in trees if flow_records(r['paper'])]
    baselines = {label: [r for r in sequences if (r['classical_kind'] == 'fingerprinting') == flag]
                 for label, flag in (('fingerprinting baseline', True), ('other baseline', False))}
    packet, other_input = ([t for t in tests if t['sequences'] == flag] for flag in (True, False))
    within = {f + ', ' + o.split()[0]: [r for r in G if r['paper']['family'] == f and o in r['paper']['codes']['objective']]
              for f in ('raw bytes', 'packet sequences', 'flow statistics')
              for o in ('masked modeling', 'contrastive learning')}
    parts = members(matched)
    rounds = {k: [r for r in matched if (r['paper']['search'] == SEARCH[0]) == flag]
              for k, flag in (('first round', True), ('later rounds', False))}
    leads = {no: [number(p['with_pretraining'])-number(p['reference']) for p in e['scores']
                  if (p['role'], p['score_scale'], p['better']) == ('changed', 'percent', 'higher')]
             for no, e in entries.items()}
    leads = [median(v) for v in leads.values() if v]
    same = {r['key'] for r in matched}
    linked = [[number(p['lead'], False) for p in e['scores'] if p['role'] == 'changed' and p['key'] in same]
              for e in entries.values()]
    linked = [median(v) for v in linked if v]
    # A changed score without a pair of its own comes from matched models if every pair of the study is matched.
    alone = {no for no in entries if {r['same_training'] for r in G if r['study'] == no} == {'yes'}}
    fitting = [[(number(p['lead'], False), number(p['reference']), p['better']) for p in e['scores']
                if (p['role'], p['score_scale']) == ('changed', 'percent') and (p['key'] in same or not p['key'] and no in alone)]
               for no, e in entries.items()]
    closed = [[100*d/(100-b) for d, b, better in v if better == 'higher' and b < 100] for v in fitting]
    fitting = [median(d for d, _, _ in v) for v in fitting if v]
    table = conditions(entries, {r['key']: r for r in G})
    altered = conditions(entries, {r['key']: r for r in G}, 'altered_series')
    alike = [r for r in table.values() if r['matched']]
    intrusions = {no for no, s in S.items() if s['task_main'] == 'intrusions and malware'}
    against = [r for r in percent if r['study'] in intrusions]
    unmatched = [r for r in G if r['same_training'] != 'yes']
    third = [r for r in F if r['scratch']]
    few = [r for r in F if r['condition'] == 'few labels']
    gains = by_study(G, 'd')
    relations = [s for s in rows if 'host and flow relations' in s['codes']['input']]
    dated = sources['reference lag']['all']
    years = Counter(s['year'] for s in rows)
    late = [s for s in rows if int(s['year']) >= 2026]

    def pretexts(sample):
        return {k: sum('contrastive learning' in s['codes']['objective'] and k in s['codes']['input'] for s in sample)
                for k in CODES['input'][:-1]}

    def bands(q):
        return {b: effect([r for r in q if r['band'] == b]) for b in BANDS}

    def encoder_share(code):
        sample = [s for s in rows if code in s['codes']['input']]
        return part(sum('transformer' in s['choices']['encoder'] for s in sample), len(sample))

    def recurrent(first, second):
        """Studies with one property, and how many of them also have the other."""
        sample = [s for s in rows if first in s['codes']['input'] | s['codes']['objective'] | s['choices']['encoder']]
        return part(sum(second in s['codes']['objective'] | s['choices']['encoder'] for s in sample), len(sample))

    several = {no: s for no, s in S.items() if len(s['choices']['task']) > 1}
    by_task = defaultdict(lambda: defaultdict(list))
    for r in G:
        if r['study'] in several:
            by_task[r['study']][r['task_group']].append(r['d'])

    def won(corpora):
        """Studies with pairs in several groups of tasks, and those whose median gain is positive in every group."""
        sample = [x for no, x in by_task.items() if len(x) > 1 and several[no]['corpus'] in corpora]
        return part(sum(all(median(v) > 0 for v in x.values()) for x in sample), len(sample))

    text = {
        'Taxonomy (2.4)': {
            'kinds of models': {f'{a} with {b}': recurrent(a, b) for a, b in (
                ('raw bytes', 'masked modeling'), ('flow statistics', 'contrastive learning'), ('flow statistics', 'masked modeling'),
                ('packet sequences', 'contrastive learning'), ('packet sequences', 'masked modeling'),
                ('context', 'shallow embedding'), ('shallow embedding', 'context'))},
            'studies dated 2022': years['2022'], 'studies dated 2026 or 2027': len(late),
            'studies with several objectives': sum(len(s['codes']['objective'] & CHOICES['objective'].keys()) > 1 for s in rows),
            'inputs of contrastive learning, all years': pretexts(rows), 'inputs of contrastive learning, 2026-2027': pretexts(late)},
        'Encoders (5)': {
            'transformers among studies with raw bytes': encoder_share('raw bytes'),
            'transformers among studies with flow statistics': encoder_share('flow statistics'),
            'relational inputs, one flow as the unit': part(sum(s['unit'] == 'flow' for s in relations), len(relations)),
            **{'models, ' + k: facts[k] for k in ('parameters stated', 'smallest and largest in millions',
                                                  'full pretraining time stated')}},
        'Corpora and adaptation (6)': {
            'pretraining on task data alone': part(sum(s['corpus'] == 'task data' for s in rows), total),
            'newest dated public dataset': {'studies': dated['studies'], 'median age in years': dated['median years']},
            'studies per public dataset': dict(Counter(sources['count']).most_common(10)),
            'full fine-tuning minus frozen encoder': {
                'pairs': len(F), 'studies': len({r['study'] for r in F}), 'full fine-tuning ahead': sum(r['d'] > 0 for r in F),
                'median': display(median(r['d'] for r in F), 2)},
            'pairs with few labels': {'pairs': len(few), 'studies': len({r['study'] for r in few}),
                                      'full fine-tuning ahead': sum(r['d'] > 0 for r in few)},
            'tests with a reference': {'pairs': len(third), 'frozen encoder below it': sum(r['fixed'] < 0 for r in third),
                                       'full fine-tuning above it': sum(r['tuned'] > 0 for r in third)},
            'updates with new data': {'studies': sum('updates with new data' in s['codes']['use'] for s in rows),
                                      **{k: sum(s['update'] == k for s in rows) for k in ('replay', 'staged', 'live')}}},
        'Input (3.4)': {
            'flow statistics from task data alone, also on another dataset or network': elsewhere(
                s for s in rows if 'flow statistics' in s['codes']['input'])},
        'Tasks (7)': {
            'studies with several groups of tasks': part(sum(len(s['choices']['task']) > 1 for s in rows), total),
            'several groups of tasks': {
                'frozen encoder only': sum(s['codes']['use'] == {'frozen encoder'} for s in several.values()),
                'with full fine-tuning': sum('full fine-tuning' in s['codes']['use'] for s in several.values()),
                'pretrained ahead in every group': won({s['corpus'] for s in rows}),
                'pretrained ahead in every group, corpus beyond the task data': won({'separate corpus', 'both'})},
            'studies by number of groups': dict(sorted(Counter(len(s['choices']['task']) for s in rows).items())),
            'intrusions and malware as the main task': len(intrusions),
            **{k + ' as an input': sum(k in S[no]['codes']['input'] for no in intrusions) for k in ('flow statistics', 'raw bytes')},
            'pretraining on task data alone': sum(S[no]['corpus'] == 'task data' for no in intrusions),
            'task data alone, also on another dataset or network': elsewhere(S[no] for no in intrusions),
            'against the best classical model': {**lead(against), 'median classical score': display(median(
                number(r['classical']) for r in against)) if against else None}},
        'Protocols (8.1)': {
            'splits of packets or messages': eras(rows, lambda s: 'packets or messages' in s['codes']['split'])},
        'Benefit (8.2)': {
            'all pairs': effect(G), 'matched pairs': effect(matched, True),
            'other pairs, pretrained lower': part(sum(r['d'] < 0 for r in unmatched), len(unmatched)),
            'middle half of the matched shares': quartiles([r['R'] for r in matched if r['R'] is not None])[::2],
            'matched, both conditions explicit': effect([r for r in matched if r['direct']]),
            'matched, conditions that the papers state': dict(sorted(Counter(
                [r['axes'][k] for k in ('architecture', 'training')].count('explicit') for r in matched).items(), reverse=True)),
            'matched, higher by more than one point': sum(r['d'] > 1 for r in matched),
            'matched, measured in F1': sum('F1' in r['metric'] for r in matched),
            'matched, measured in accuracy': sum(r['metric'] == 'accuracy' for r in matched),
            'matched, by input and measure': {label: {k: effect([r for r in parts[k] if test(r)]) for k in INPUTS if k != INPUTS[1]} for label, test in (
                ('F1', lambda r: 'F1' in r['metric']), ('accuracy', lambda r: r['metric'] == 'accuracy'),
                ('reference without any pretraining', lambda r: r['left'] == 'none'))},
            'matched, one value per study': {k: {'studies': len(v), 'share': display(median(median(x) for x in v.values()), 2) if v else None}
                                             for k, q in (('all', matched), *((k, parts[k]) for k in INPUTS if k != INPUTS[1]))
                                             for v in [by_study([r for r in q if r['R'] is not None], 'R')]},
            'matched, reference without any pretraining': effect([r for r in matched if r['left'] == 'none']),
            'matched, without a recorded doubt': {**effect([r for r in matched if not r['doubt']]),
                                                  'both conditions explicit': sum(r['direct'] and not r['doubt'] for r in matched)},
            'matched, without an unclear test, a conflicting score or tuning on the test data': effect(
                [r for r in matched if r['flags'].isdisjoint({'protocol', 'conflict', 'tuning'})], True),
            'matched, share by input without and with a recorded doubt': {
                k: [effect([r for r in parts[k] if bool(r['doubt']) == doubt])['share'] for doubt in (False, True)] for k in INPUTS},
            'matched, repeated runs': effect(repeated),
            'matched, by reference score': bands(matched),
            **{'matched, ' + k: effect([r for r in matched if (r['paper']['search'] == SEARCH[0]) == first], True)
               for k, first in (('first round of the search', True), ('after the first round', False))},
            'matched, below 60 without constant guesses': effect([r for r in matched if r['b'] < 60 and not r['single']]),
            'share against the reference within studies': directions(matched, 'R'),
            'prediction across the datasets of a study': predictions(matched),
            'prediction across a change of conditions': carried(table),
            'prediction across a change, matched models': carried({no: r for no, r in table.items() if r['matched']}),
            **({'prediction across an altered input': carried(altered)} if altered else {}),
            'lead by labels per class': budgets(entries),
            'references of at least 90': {'of all pairs': part(sum(r['b'] >= 90 for r in G), len(G)),
                                          'gain': effect([r for r in G if r['b'] >= 90])['gain']},
            'references of at least 98, pretrained lower': part(sum(r['b'] >= 98 and r['d'] < 0 for r in G),
                                                                sum(r['b'] >= 98 for r in G)),
            'matched pairs on USTC-TFC2016': benchmark(matched, 'USTC-TFC'),
            'matched, protocol fields among the inputs': effect([r for r in matched if 'protocol fields' in r['paper']['codes']['input']]),
            'matched, protocol fields alone': effect([r for r in matched if r['paper']['codes']['input'] == {'protocol fields'}]),
            'matched, raw bytes': effect([r for r in raw if r['same_training'] == 'yes']),
            'matched, other inputs': effect([r for r in rest if r['same_training'] == 'yes']),
            **{'matched, ' + k: group([r for r in within[k] if r['same_training'] == 'yes']) for k in ('raw bytes, masked', 'raw bytes, contrastive')},
            **{k: effect(within[k], True) for k in ('packet sequences, masked', 'packet sequences, contrastive')}},
        'Lead over classical models (8.3)': {
            'most classical pairs of one study, bytes or packet sequences': max(Counter(r['study'] for r in sequences).values(), default=0),
            'three models, bytes or packet sequences': between(packet),
            'fingerprinting baseline in these tests': part(sum(t['fingerprint'] for t in packet), len(packet)),
            'three models, other inputs': between(other_input), 'three models, all': between(tests),
            'part of the lead before pretraining, bytes or packet sequences': lead_before(packet),
            **{'part of the lead before pretraining, ' + k: lead_before([t for t in packet if t['fingerprint'] == flag])
               for k, flag in (('fingerprinting baseline', True), ('other baseline', False))},
            **{'classical, ' + k: lead(q) for k, q in baselines.items()}, 'classical, other inputs': lead(others),
            'classical, decision trees and their ensembles against other inputs': lead(trees),
            'classical, decision trees and their ensembles on the same fields': lead([r for r in trees if r['fields'] == 'same']),
            'classical, decision trees and their ensembles against flow records': {**lead(records, True), **lead_in_gap(records)},
            **{'classical, input fields ' + k: lead([r for r in percent if r['fields'] == k]) for k in FIELDS}},
        'Groups of matched pairs (8.2)': {k: group(q) for k, q in parts.items()},
        'Differences between groups of matched pairs (8.2)': {
            **group_differences({**parts, **rounds}),
            **{f'{k}, {label}': effect([r for r in parts[k] if any(r is x for x in sample)]) for label, sample in (
                ('repeated runs', parts['repeated runs']), ('new group, period, or network', parts['new group, period, or network']))
               for k in INPUTS if k != INPUTS[1]}},
        'Shortcuts (8.4)': {
            'raw bytes, shortcut test': part(sum(s['T2'] == 'yes' for s in raw_studies), len(raw_studies)),
            'raw bytes, later traffic': part(sum(s['T4'] == 'yes' for s in raw_studies), len(raw_studies)),
            **{k + ', held-out group, time or network': effect(
                [r for r in q if not r['paper']['codes']['split'].isdisjoint(HOLDOUT)])
               for k, q in (('raw bytes', raw), ('other inputs', rest))}},
        'Transfer (8.5)': {
            'pretrained ahead under change': part(sum(x > 0 for x in leads), len(leads)),
            'pretrained ahead under change, matched pairs': part(sum(x > 0 for x in linked), len(linked)),
            'pretrained ahead under change, matched models': part(sum(x > 0 for x in fitting), len(fitting)),
            'lead under change, matched models': {
                'studies': len(fitting), 'median points': display(median(fitting), 2) if fitting else None,
                'median share of the gap': display(median(median(v) for v in closed if v), 2) if any(closed) else None},
            'pretrained ahead on all tests': part(sum(median(v) > 0 for v in gains.values()), len(gains)),
            'before and after a change': {
                'studies': len({r['study'] for r in table.values()}), 'rows': len(table), 'both models lost': sum(all(
                    r['changed'][k] < r['original'][k] for k in ('reference', 'pretrained')) for r in table.values()),
                'lead in points': changed_sign('lead'), 'lead as a share of the gap': changed_sign('share'),
                'growing share among matched models': part(sum(
                    r['changed']['share'] > r['original']['share'] for r in alike), len(alike))},
            **{'study ' + no: {'matched': 'yes' if r['matched'] else 'no', **{
                role: [display(r[role][k]) for k in ('reference', 'pretrained', 'lead')] for role in ('original', 'changed')}}
               for no, r in sorted(table.items(), key=lambda x: x[1]['original']['lead']-x[1]['changed']['lead'])}},
        'Practice (8.6)': {
            **{k.replace('_', ' '): eras(rows, lambda s: s[k] == 'yes')
               for k in (*TESTS, 'repeated_runs', 'inference_cost')},
            'T1 to T4 all': yes(*TESTS[:4]),
            'none of T1 to T4': sum(all(s[t] == 'no' for t in TESTS[:4]) for s in rows),
            'T5 among the studies with T1': part(yes('T1', 'T5'), yes('T1')),
            **{'models, ' + k: facts[k] for k in ('public link to code', 'public weights known')}},
        'Directions (9)': {
            'host or graph as the unit': sum(s['unit'] in ('host', 'graph') for s in rows),
            'studies without a reference': part(total-yes('T1'), total)},
    }
    benefit = text['Benefit (8.2)']
    text['Abstract and conclusion'] = {
        'studies': total, 'matched pairs, pretrained higher': part(benefit['matched pairs']['higher'], len(matched)),
        'median share of the matched pairs': benefit['matched pairs']['share'],
        'median share with repeated runs': benefit['matched, repeated runs']['share'],
        'references of at least 90': benefit['references of at least 90']['of all pairs'],
        'both models under changed conditions': yes('T5')}
    extra = {
        'gain against the reference within studies': {k: directions(q, 'd') for k, q in (('matched', matched), ('all', G))},
        'input and labels of the matched pairs': sides(matched),
        'what the reference lacks': lacking(G, matched),
        'losses by reference score': {
            label: part(sum(lo <= r['b'] < hi and r['d'] < 0 for r in G), sum(lo <= r['b'] < hi for r in G))
            for label, lo, hi in (('below 90', 0, 90), ('90 to 98', 90, 98), ('98 and above', 98, 101))},
        'ISCX-VPN': benchmark(matched, 'ISCX-VPN'), 'USTC-TFC': benchmark(matched, 'USTC-TFC'),
        'all, raw bytes': effect(raw, True), 'all, other inputs': effect(rest, True),
        'share by input and objective': {k: effect(q) for k, q in within.items()},
        'classical, bytes or packet sequences': lead(sequences, True), 'classical, other inputs': lead(others, True),
        'after the joint exclusion': {'bytes or packet sequences': lead([r for r in sequences if r['clean']]),
                                      'other inputs': lead([r for r in others if r['clean']])},
        'tests with a fingerprinting baseline': between([t for t in tests if t['fingerprint']]),
        'tests with another baseline': between([t for t in tests if not t['fingerprint']])}
    return text, extra


def compute(full=True):
    S = studies()
    families(S)
    g, c, f = comparisons(S)
    tests = steps(g, c)
    # Establish identities and scope before any resampling.
    changes, entries = shifts(S, g)
    evidence = {'G coverage': coverage(S, g), 'scores': score_counts(g, c, f), 'T5': changes,
                'studies examined for context': context(S), 'inference timing': timing(S, c),
                'corpora': corpora(S), 'reporting': reporting(S), 'labels': labels(S, g),
                'alteration from gradients in the tests of evasion with a reference': {
                    k: Counter(s['gradient'] for s in S.values() if s['gradient'] != '-' and (k == 'all studies' or s['task_main'] == 'intrusions and malware'))
                    for k in ('all studies', 'intrusions and malware as the main task')},
                'tests by others': by_others(S, g.values()), **study_tables(S), 'pairs that differ in one component': coupling(S)}
    text, extra = article(S, list(g.values()), c, f, tests, entries, evidence['corpora'], models(S))
    tables = {'tables of groups': group_tables(list(g.values()), c, tests)} if full else {}
    extra['sweeps of the amount of pretraining'] = sweeps(S, g, [r for r in g.values() if r['same_training'] == 'yes'])
    return {'article': text, 'further results': extra, **tables, **evidence, 'gain': gain_tables(list(g.values()), full),
            'margin over classical models': classical(c, full), 'full fine-tuning minus frozen encoder': frozen(f)}


def phrase(x):
    """One line for a number, an interval or a group of labelled numbers."""
    if isinstance(x, dict):
        if x.keys() == {'count', 'of', 'percent'}:
            return f"{x['count']} of {x['of']} ({x['percent']}%)"
        return ', '.join(f'{k} ({phrase(v)})' if isinstance(v, dict) and 'of' not in v else f'{k} {phrase(v)}'
                         for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return '[' + ', '.join(map(str, x)) + ']'
    return '-' if x is None else str(x)


def show_article(result):
    print('\nArticle')
    print('Gains and leads are in points, shares of the gap and of studies in percent.')
    for section, lines in result['article'].items():
        print('\n' + section)
        for label, value in lines.items():
            print(fill(f'{label}: {phrase(value)}', 118, initial_indent='  ', subsequent_indent=' '*6))
        if section.startswith('Taxonomy'):
            print('  Percentage of studies' + ' '*24 + ''.join(f'{k:>11}' for k in ERAS))
            for label, row in result['taxonomy'].items():
                shares = (display(Decimal(100)*v['count']/v['of'], 0) if v['of'] else None for v in row.values())
                print(f'    {label:43}' + ''.join(f"{'-' if v is None else format(v, '.0f'):>11}" for v in shares))


def show(result):
    counts = result['study counts']
    print(f"Studies: {counts['studies']}    " + '    '.join(f'{t}: {counts[t]}' for t in TESTS))
    print('Partitions: ' + ', '.join(f"{counts['partition'].get(k, 0)} {k}" for k in SPLITS))
    print('T1 studies: ' + ', '.join(f'{v} {k}' for k, v in result['G coverage'].items()))
    print('\nPretraining benefit                       Pairs  Studies    G (points)    R (%)')
    gain = result['gain']
    for label, key in [('All', 'all'), ('Matched encoder and training', 'same training'),
                       ('Both models described', 'direct'), ('Matched, no prior training left', NONE),
                       ('Also explicit start', START)]:
        x = gain[key]['all']
        if x:
            print(f"{label:41} {x['comparisons']:5} {x['studies']:8} {x['G (2 decimals)']:13.2f}"
                  f" {str(x['R (2 decimals)'] if x['shares'] else '-'):>8}")
    print('G is the median gain. R is the median share of the gap closed.')
    x = result['further results']['sweeps of the amount of pretraining']
    y, x = x['pairs that differ in the amount'], x['matched pairs with them']
    print(f"With the {y['pairs']} pairs of effort.csv, in which the amount of pretraining differs, in some with\n"
          f"other settings, the matched pairs have a median gain of {x['gain']} points\n"
          f"and close {x['share']}% of the gap ({x['pairs']} pairs, {x['higher']} higher, {x['equal']} equal, {x['lower']} lower).")
    print('\nScore differences                          Pairs  Studies   Median    95% interval')
    c = result['margin over classical models']
    z = result['full fine-tuning minus frozen encoder']
    for label, x in [('Classical, same inputs', c['all']['same']),
                     ('Classical, different inputs', c['all']['other']),
                     ('Classical, relation unclear', c['all']['unclear']),
                     ('Full fine-tuning minus frozen', z['all'])]:
        if x:
            ci = ' to '.join(f'{v:.1f}' for v in x['interval']) if x['studies'] > 1 else '-'
            print(f"{label:42} {x['comparisons']:5} {x['studies']:8} {x['median']:8.1f}   {ci:>13}")
    ref = z['with a reference model']
    print(f"Frozen below reference in {ref['frozen encoder below it']} of {ref['comparisons']} third-arm comparisons.")
    print()
    for label, values in result['pairs that differ in one component'].items():
        if label in ('all', 'landmark models'):
            print(f"One component differs ({label}): {values['differ in one']} of {values['pairs']} study pairs")
    sources, ctx, shift = result['corpora'], result['studies examined for context'], result['T5']
    print(f"Pretraining sources: {sources['studies describing a source']} described, "
          f"{sources['reference lag']['all']['studies']} with a dated family")
    print(f"Context: {ctx['studies']} studies, {ctx['no-context comparison'].get('yes', 0)} tested removal, "
          f"{ctx['random-context control']} tested replacement")
    for label, facts in result['reporting'].items():
        print(f'Reported by {label}: ' + ', '.join(f"{v['all']['count']} {k}" for k, v in facts.items()))
    x = result['labels']['all']
    print(f"Several numbers of labels: {x['tests']} tests, median gain {x['gain with the fewest labels']['median']} points with the fewest and "
          f"{x['gain with the most labels']['median']} with the most")
    x = result['tests by others']['against random weights']
    print(f"Tests by others against random weights: {x['tests']}, ahead {x['ahead']}, within one point {x['within one point']}, behind {x['behind']}")
    for name in ('NetCLR', 'encoders of bytes'):
        x = result['tests by others'][name]
        print(f"  {name}: {x['tests']} tests from {x['sources']} sources, median share of the gap {x['share of the gap']}%, median {x['median']} points")
    print(f"T5: {shift['with scores']} studies with scores, {shift['shared measure']} with the same measure "
          "in both conditions")
    show_article(result)
    print('\nUse --json for all estimates, strata and intervals.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='print all tables as JSON')
    args = parser.parse_args()
    try:
        result = compute(args.json)
        if args.json:
            print(json.dumps(result, allow_nan=False, indent=2))
        else:
            show(result)
    except (ValueError, KeyError, TypeError, AttributeError, InvalidOperation, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
