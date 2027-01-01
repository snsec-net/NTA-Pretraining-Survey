"""Reproduce the F1 checks from published digits using only the standard library.

Run alongside f1_values.csv, graph_means.csv, classical.csv, gain.csv and
frozen.csv. In the working tree the dataset names are in gain_sources.csv.
A row is a score occurrence, so a model shared by two comparisons
appears twice. This is not a count of independent estimates.
"""
import csv
from collections import Counter, defaultdict
from decimal import Decimal as D
from fractions import Fraction as Q
from pathlib import Path


def require(test, message):
    if not test:
        raise ValueError(message)


def value(raw):
    s = raw.strip().removesuffix('%')
    d = D(s)
    require(d.is_finite() and 0 <= d <= 100, 'Out of range: ' + raw)
    return d


def interval(raw, multiplier):
    # Closed bounds allow either tie-breaking convention.
    v = value(raw)
    if raw.strip().endswith('%'):       # a table can print F1 as a fraction beside precision and recall in percent
        multiplier = 1
    elif raw.strip() == '1' and multiplier == 1:        # a table of percentages can print the full score as 1
        multiplier = 100
    require(multiplier in (1, 100) and v*multiplier <= 100, 'Bad scale ' + raw)
    delta = Q(10)**v.as_tuple().exponent / 2
    return max(Q(0), (Q(v)-delta)*multiplier), min(Q(100), (Q(v)+delta)*multiplier)


def harmonic(p, r):
    return 2*p*r/(p+r) if p+r else Q(0)


def bounds(p, r, f, scale):
    pl, ph = interval(p, scale)
    rl, rh = interval(r, scale)
    fl, fh = interval(f, scale)
    ceiling, floor = harmonic(ph, rh), max(0, pl+rl-100)
    # For common weights the harmonic mean of the means bounds mean F1 above.
    # The pointwise bound F1 >= P + R - 100 also holds after averaging.
    common = 'above' if fl > ceiling else 'below' if fh < floor else 'compatible'
    arithmetic = 'above' if 2*fl > ph+rh else 'compatible'
    pooled = 'above' if fl > ceiling else 'below' if fh < harmonic(pl, rl) else 'overlap'
    return common, arithmetic, pooled


ROLES = {'C': ('pretrained', 'classical'), 'G': ('with_pretraining', 'from_scratch'),
         'F': ('full', 'frozen', 'scratch')}
OMIT = {'mixed', 'likely mixed'}
CHECK = {'common', 'conditional'}


def evaluate(row):
    p, r, f = (row[t] for t in ('precision', 'recall', 'f1'))
    status = row['aggregation']
    require(status in OMIT | CHECK | {'missing', 'graph mean'}, 'Unknown aggregation')
    if status == 'graph mean':
        require((p, r, f, row['scale']) == ('-',)*4, 'A graph mean has no single printed triple')
        return ('-',)*3
    scale = int(row['scale'])
    require(scale in (1,100) and value(f)*scale == value(row['score_pct']),
            'F1 transcription ' + row['key'] + ' ' + row['arm'])
    for x in p, r, f:
        if x != '-':
            interval(x, scale)
    require(not f.endswith('%') or scale == 1, 'Printed percent has the wrong scale')
    if '-' in (p, r):
        require(status == 'missing', 'Missing precision or recall misclassified')
        return ('-',)*3
    require(status != 'missing', 'Complete operands marked missing')
    if status in OMIT:
        require(row['basis'].strip(), 'Reason missing for different aggregation scopes')
        return ('-',)*3
    return bounds(p, r, f, scale)


def verify_graphs(graphs, calculated):
    by_group = defaultdict(dict)
    for row in graphs:
        tag = row['key'], row['arm']
        require(tag in calculated and row['study'] == calculated[tag]['study'], 'Unlinked graph')
        points = by_group[tag]
        require(row['graph'] and row['graph'] not in points, 'Missing or repeated graph label')
        bounds(row['P'], row['R'], row['F1'], 100)
        points[row['graph']] = value(row['F1'])*100
    require(calculated.keys() == by_group.keys(), 'Missing graph results')
    for (key, arm), values in by_group.items():
        target = calculated[key, arm]
        require(values.keys() == by_group[key, '1'].keys(), 'Different sets of graphs')
        require(len(values) == int(target['graphs']), 'Wrong graph count')
        mean = sum(values.values()) / len(values)
        require(mean.quantize(D('0.01')) == value(target['score_pct']), 'Different graph mean')


def verify(pairs, rows, graphs):
    expected, seen, calculated = {}, set(), {}
    for pair in pairs:
        key = pair['key']
        require(key not in seen, 'Duplicate pair ' + key)
        seen.add(key)
        if 'F1' not in pair['metric']:
            continue
        for index, name in enumerate(ROLES[key[0]], 1):
            if name == 'scratch' and not pair[name]:
                continue
            expected[key, str(index)] = pair, name
    get = Counter()
    for row in rows:
        tag = row['key'], row['arm']
        require(tag in expected, 'Unknown or repeated score ' + str(tag))
        pair, name = expected.pop(tag)
        require(all(pair[x] == row[x] for x in ('key', 'dataset', 'study', 'metric')) and
                name == row['role'] and value(pair[name]) == value(row['score_pct']),
                'Wrong comparison or arm ' + str(tag))
        require(row['place'].strip(), 'Missing location ' + str(tag))
        if row['aggregation'] == 'graph mean':
            calculated[tag] = row
        else:
            require(row['graphs'] == '-', 'Unexpected count of graphs')
        result = evaluate(row)
        require(result == tuple(row[k] for k in ('common_weights', 'arithmetic', 'pooled')),
                'Stored and computed results differ ' + str(tag))
        get[row['aggregation'], result[0]] += 1
    require(not expected, 'Missing score ' + str(next(iter(expected), '')))
    verify_graphs(graphs, calculated)
    return get


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def comparisons(root):
    gains = read(root/'gain.csv')
    # The public file has dataset names. Match the working files by key,
    # including non-F1 pairs, even if somebody has resorted either table.
    if (root/'gain_sources.csv').exists():
        by_key = {}
        for source in read(root/'gain_sources.csv'):
            key = source['key']
            require(key not in by_key and source['dataset'].strip(), 'Invalid gain source ' + key)
            by_key[key] = source['dataset']
        for gain in gains:
            key = gain['key']
            require(key in by_key, 'No unique gain source ' + key)
            require(gain.setdefault('dataset', by_key[key]) == by_key.pop(key),
                    'Conflicting gain dataset ' + key)
        require(not by_key, 'Unused gain source')
    require(all(g.get('dataset', '').strip() for g in gains), 'Missing gain dataset names')
    return read(root/'classical.csv') + gains + read(root/'frozen.csv')


def main():
    root = Path(__file__).resolve().parent
    pairs = comparisons(root)
    rows, graphs = read(root/'f1_values.csv'), read(root/'graph_means.csv')
    counts = verify(pairs, rows, graphs)
    examined = [r for r in rows if r['aggregation'] in CHECK]
    violations = [r for r in examined if r['common_weights'] in ('above', 'below')]
    print('All F1 entries:', len(rows), 'in', len({r['key'] for r in rows}), 'pairs')
    print('By scope and common-weight result:', dict(sorted(counts.items())))
    print('Common-weight screen:', len(examined), 'entries,', len(violations),
          'incompatible entries in', len({r['key'] for r in violations}), 'pairs')
    print('Graph-level results:', dict(Counter(bounds(g['P'], g['R'], g['F1'], 100)[0]
                                              for g in graphs)))


if __name__ == '__main__':
    main()
