"""Recompute Tables III and VI and the medians of Fig. 8 from studies.csv and gain.csv."""
import csv
from statistics import median

studies = list(csv.DictReader(open('studies.csv', encoding='utf-8')))
gain = list(csv.DictReader(open('gain.csv', encoding='utf-8')))
periods = [('2014-20', 2014, 2020), ('2021-22', 2021, 2022), ('2023-24', 2023, 2024), ('2025', 2025, 2025), ('2026-27', 2026, 2027), ('All', 2014, 2027)]
groups = [[s for s in studies if a <= int(s['year']) <= b] for _, a, b in periods]


def row(name, test):
    print(f'  {name:28}' + ''.join(f'{100 * sum(map(test, g)) / len(g):9.0f}' for g in groups))


def values(column, *names):
    for name in names:
        accepted = set(name.split(' | '))
        row(name.replace(' | ', ' or '), lambda s: bool(accepted & set(s[column].split('; '))))


def yes(column, name):
    row(name, lambda s: s[column] == 'yes')


def tests(s):
    return sum(s[t] == 'yes' for t in ('T1', 'T2', 'T3', 'T4'))


print('Table III, % of studies\n' + ' ' * 30 + ''.join(f'{p[0]:>9}' for p in periods))
print(f'  {"number of studies":28}' + ''.join(f'{len(g):9}' for g in groups))
values('input', 'raw bytes', 'protocol fields', 'packet sequences', 'flow statistics', 'host and flow relations')
values('objective', 'autoencoding', 'masked modeling', 'context | next token', 'contrastive learning', 'graph pretext')
values('corpus', 'task data', 'separate corpus | both')
values('unit', 'packet', 'flow', 'trace | window', 'host | graph')
values('use', 'full fine-tuning', 'frozen encoder', 'parameter-efficient tuning', 'update after deployment')

print('\nTable VI, % of studies')
values('split', 'random over packets', 'random over flows', 'by capture, host, or user', 'by time', 'other dataset or network', 'published split', 'not described')
yes('T1', 'training from scratch (T1)')
yes('T2', 'effect of shortcuts (T2)')
yes('T3', 'on another network (T3)')
yes('T4', 'effect of later traffic (T4)')
yes('T5', 'gain under a shift (T5)')
row('none of T1 to T4', lambda s: tests(s) == 0)
row('one', lambda s: tests(s) == 1)
row('two or three', lambda s: tests(s) in (2, 3))
row('all four', lambda s: tests(s) == 4)
yes('classical_model', 'classical model')
yes('repeated_runs', 'repeated runs')
yes('inference_cost', 'inference time or rate')
yes('memory', 'memory')
yes('classical_cost', 'also for a classical model')

print('\nFig. 8, median gain in points')
pairs = [(float(g['from_scratch']), float(g['with_pretraining']) - float(g['from_scratch'])) for g in gain]
for low, high in [(0, 60), (60, 80), (80, 90), (90, 100.1)]:
    d = [y for x, y in pairs if low <= x < high]
    r = [100 * y / (100 - x) for x, y in pairs if low <= x < min(high, 100)]
    print(f'  score from scratch {low:3} to {min(high, 100):3}: {median(d):5.1f}  (n={len(d)}), {median(r):2.0f}% of the remaining error')
by_study = {}
for g, (_, d) in zip(gain, pairs):
    by_study.setdefault(g['study'], []).append(d)
print(f'  median over the {len(by_study)} studies: {median(median(d) for d in by_study.values()):.1f}')
