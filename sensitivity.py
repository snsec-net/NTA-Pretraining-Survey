#!/usr/bin/env python3
"""Recalculate omission analyses using only the distributed CSVs.

With no arguments, verify sensitivity.csv. With --csv, write it to stdout.
With --details, report the effect of deleting each study or pair in turn.
With --intervals, resample studies under five exclusion rules.
With --alternatives, replace selected rows by other printed results.
With --omit C13 G154, for example, drop specified comparison keys together.
The filters apply to comparisons, including any third score in a frozen row.
"""
import argparse
from collections import defaultdict
from csv import DictReader, DictWriter
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path
from random import Random
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
FLAGS = 'identity protocol training selection dependence conflict tuning scope'.split()
SCREENS = ('arithmetic', 'common_weights', 'pooled')
HEAD = ('scenario', 'sample', 'omitted', 'comparisons', 'studies', 'wins', 'ties',
        'losses', 'studies_with_loss', 'median_pp', 'by_study_pp', 'shares',
        'median_share_pct', 'by_study_share_pct')


def read(folder, name):
    with (folder / (name+'.csv')).open(encoding='utf-8', newline='') as f:
        rows = list(DictReader(f))
    if not rows or any(None in r or None in r.values() for r in rows):
        raise ValueError('Empty or malformed '+name)
    return rows


def index(rows, prefix=''):
    result = {r['key']: r for r in rows}
    if len(result)!=len(rows) or not all(k and k.startswith(prefix) for k in result):
        raise ValueError('Duplicate, absent or wrong comparison keys')
    return result


def load(folder=ROOT):
    c, g, f = (index(read(folder, n), n[0].upper()) for n in ('classical','gain','frozen'))
    ref = index(read(folder, 'reference_check' if (folder / 'reference_check.csv').is_file()
                     else 'gain_reference'), 'G')
    notes = index(read(folder, 'design_checks'))
    if list(ref)!=list(g) or notes.keys()!=c.keys()|g.keys()|f.keys():
        raise ValueError('Mismatched pair sets or order of references')
    design = index(read(folder,'architecture'), 'G')
    linked = index(read(folder,'frozen_controls'), 'F')
    if list(design)!=list(g) or set(linked)!={k for k in f if f[k]['scratch']}:
        raise ValueError('Architecture or linked-reference keys differ')
    used = set()
    for k,r in linked.items():
        target = r['gain_key']
        if target in used or target not in g:
            raise ValueError('Repeated or missing third-arm link for '+k)
        used.add(target)
        control, observation = ref[target], f[k]
        if (r['study']!=observation['study'] or r['study']!=control['study']
                or control['metric'].removesuffix('-score')!=observation['metric'].removesuffix('-score')
                or D(control['with_pretraining'])!=D(observation['full'])
                or D(control['from_scratch'])!=D(observation['scratch'])
                or observation['edition']!=control['edition'] or g[target]['same_training']!='yes'
                or any(control[x]!=r[x] for x in ('pretraining_left','random_start_stated'))):
            raise ValueError('Unmatched third arm '+k)
        explicit = r['pretraining_left']=='none' and r['random_start_stated']=='yes'
        if r['explicit_control']!=('yes' if explicit else 'no'):
            raise ValueError('Incorrect third-arm code for '+k)
        observation.update(linked_reference=target)
    for k, r in g.items():
        d = design[k]
        axes = {d['architecture'],d['training']}
        flag = 'no' if 'different' in axes else 'unclear' if 'unclear' in axes else 'yes'
        if (not axes<=set(('explicit','inferred','different','unclear'))
                or flag!=r['same_training'] or d['same_training']!=flag or r['study']!=d['study']
                or not all(d[x].strip() for x in ('locator','architecture_basis','training_basis','qualification'))):
            raise ValueError('Invalid architecture or training evidence for '+k)
        r.update(direct=axes=={'explicit'})
        if r['study']!=ref[k]['study'] or r['same_training'] not in ('yes','no','unclear'):
            raise ValueError('Incorrect gain reference for '+k)
        for name in ('metric','with_pretraining','from_scratch','dataset'):
            if name in ref[k] and name in r and r[name]!=ref[k][name]:
                raise ValueError('Incorrect reference '+name+' for '+k)
    for k, row in c.items():
        if row['better'] not in ('lower','higher') or row['score_scale'] not in ('percent','native'):
            raise ValueError('Incorrect sign or scale '+k)
    for k, row in notes.items():
        if row['study']!=(c.get(k) or g.get(k) or f.get(k))['study']:
            raise ValueError('Unlinked design check for '+k)
        if row['flags']!='-' and not set(row['flags'].split('; '))<=set(FLAGS):
            raise ValueError('Unknown flag for '+k)
        if any(row[x] not in ('complete','partial','outside','untested','not F1') for x in SCREENS):
            raise ValueError('Missing diagnostic for '+k)
    return c, g, f, ref, notes, read(folder,'f1_values')


def scores(rows):
    c,g,f,ref,notes,cells = rows
    # Each entry holds study, oriented difference, and share where defined.
    samples = {label:{} for label in ('C','C same','C other','C unclear','G','G matched',
                                        'G none','G explicit start','G direct','F','Fixed vs reference',
                                        'Full vs reference','Fixed vs none','Full vs none',
                                        'Fixed vs explicit start','Full vs explicit start')}
    for k,r in c.items():
        if r['score_scale']!='percent':
            continue
        a,b = D(r['pretrained']),D(r['classical'])
        if not (0<=a<=100 and 0<=b<=100):
            raise ValueError('Invalid percentage '+k)
        result = r['study'], a-b if r['better']=='higher' else b-a, None
        relation = r.get('fields',r.get('input_features'))
        samples['C'][k] = samples['C '+relation][k] = result
    for k,r in g.items():
        a,b = D(r['with_pretraining']),D(r['from_scratch'])
        if not (0<=a<=100 and 0<=b<=100):
            raise ValueError('Invalid percentage '+k)
        result = r['study'], a-b, (100*(a-b)/(100-b) if b<100 else None)
        samples['G'][k] = result
        if r['same_training']=='yes':
            samples['G matched'][k] = result
            if r['direct']:
                samples['G direct'][k] = result
            if ref[k]['pretraining_left']=='none':
                samples['G none'][k] = result
                if ref[k]['random_start_stated']=='yes':
                    samples['G explicit start'][k] = result
    for k,r in f.items():
        a,b = D(r['full']),D(r['frozen'])
        if not (0<=a<=100 and 0<=b<=100 and (not r['scratch'] or 0<=D(r['scratch'])<=100)):
            raise ValueError('Invalid percentage '+k)
        samples['F'][k] = r['study'], a-b, None
        if r['scratch']:
            samples['Fixed vs reference'][k] = r['study'], b-D(r['scratch']), None
            samples['Full vs reference'][k] = r['study'], a-D(r['scratch']), None
            for subset in ('none','explicit start'):
                if r['linked_reference'] in samples['G '+subset]:
                    for mode in ('Fixed','Full'):
                        samples[mode+' vs '+subset][k] = samples[mode+' vs reference'][k]
    return samples


def exclusions(rows):
    c,g,f,ref,notes,cells = rows
    flags = {t:{k for k,r in notes.items() if t in r['flags'].split('; ')} for t in FLAGS}
    recurrent = {k for k,r in notes.items() if r['recurring']!='-'}
    out = {'reported':set(),**flags,'recurring':recurrent}
    # A mixed, absent or differently structured operand cannot fail a test.
    # Conditional screens assume a shared aggregation, even when unspecified.
    for screen in SCREENS:
        out[screen] = {k for k,r in notes.items() if r[screen]=='outside'}
    cw = out['common_weights']
    out['documented outside'] = {r['key'] for r in cells if r['aggregation']=='common'
                                 and r['common_weights'] in ('above','below')}
    out['conditional outside'] = {r['key'] for r in cells if r['aggregation']=='conditional'
                                  and r['common_weights'] in ('above','below')}
    if out['documented outside']|out['conditional outside']!=cw:
        raise ValueError('Arm and comparison screens disagree')
    out['mixed'] = {r['key'] for r in cells if r['aggregation'] in ('mixed','likely mixed')}
    out['missing'] = {r['key'] for r in cells if r['aggregation']=='missing'}
    out['require complete'] = {k for k,r in notes.items() if r['common_weights']
                               not in ('not F1','complete')}
    out['require documented'] = (out['require complete'] |
                                 {r['key'] for r in cells if r['aggregation']!='common'})
    out['identity or bounds'] = flags['identity']|cw
    out['design or bounds'] = flags['identity']|flags['protocol']|recurrent|cw
    out['all flags'] = set().union(*flags.values(),recurrent)
    out['joint'] = out['all flags']|cw
    out['joint complete'] = out['joint']|out['require complete']
    out['single class'] = {k for k,r in g.items() if r['note'].lower().strip()=='single class'}
    out['FlowPrint'] = {k for k,r in c.items() if 'flowprint' in r['classical_model'].casefold()}
    out['lower is better'] = {k for k,r in c.items() if r['better']=='lower'}
    # Targeted checks. Keys are stable across omissions and changes of edition.
    out['RF 255'] = {'C13','C14','C15','C16'}
    out['initial F1'] = {'C312','C341'}
    out['RF 255 and initial F1'] = out['RF 255']|out['initial F1']
    out['RF 255 or bounds'] = out['RF 255']|cw
    out['port rule 297'] = {'C22'}
    out['early tables'] = {'G257','G314','G342','G551','G552','G553'}
    # A different network capture may replay the same underlying source flows.
    # Retain theta3 for CIRA, theta1 for ISCX, and all twelve live captures.
    out['one replay per source'] = {f'G{i}' for i in (*range(471,477),*range(489,496))
                                    if i not in (473,490)}
    out['possible DoH overlap'] = {'G429','G430'}
    out['replay and DoH overlap'] = out['one replay per source'] | out['possible DoH overlap']
    out['paired display uncertainty'] = {'G356','G376','G385','G439','G443','G523'}
    out['study 299 cross-table pairing'] = {'G524','G525','G526','G527'}
    out['recurring packet scores'] = {'G8','G376'}
    out['five pooled support checks'] = {'G453','G455','G489','G166','C344'}
    out['four fixed encoder studies'] = {f'G{i}' for i in (151,152,153,336,337,338,402,403,404,405,
                                                              505,506,507,519,520,521)}
    out['weekly adaptation'] = {f'G{i}' for i in range(456,469)}
    out['trace groups and open world'] = {f'G{i}' for i in range(548,553)}
    out['long payload'] = {'G345'}
    out['repeated ablation'] = {'G22'}
    out['clustering text conflict'] = {'G220','G221','G222'}
    out['graph averages'] = {'G69','G71'}
    out['interleaved pretraining'] = {'G339','G340','G341'}
    out['data declaration'] = set('C56 C57 C58 C440 G151 G152 G153 G336 G337 G338'.split())
    out['tree panel'] = {'C82','C83','C84','C85'}
    out['repeated tree'] = {'C85'}
    out['automated selection'] = {'C258','C259','C263'}
    out['implicit non-neural control'] = {'C39','C244','C245','C529','C530','C531','C532'}
    out['figure conflict 93'] = {'F1','F2','F3','F4'}
    out['F48 to F50'] = {'F48','F49','F50'}
    out['C80 and G215'] = {'C80','G215'}
    out['violation rates'] = {'C542','C543'}
    for name,keys in out.items():
        if not keys<=notes.keys():
            raise ValueError('Stale keys in '+name)
    return out


def show(x):
    rounded = x.quantize(D('.01'),rounding=ROUND_HALF_UP)
    return f'{rounded if rounded else abs(rounded):.2f}'


def medians(group, form):
    if not group:
        return '', ''
    return (form(median(v for vs in group.values() for v in vs)),
            form(median(median(vs) for vs in group.values())))


def summary(label, name, sample, omitted, form=show):
    differences, shares = defaultdict(list), defaultdict(list)
    wins = ties = losses = 0
    for k,(study,d,share) in sample.items():
        if k in omitted:
            continue
        differences[study].append(d)
        wins += d>0
        ties += d==0
        losses += d<0
        if share is not None:
            shares[study].append(share)
    n = wins+losses+ties
    return (label, name, len(sample)-n, n, len(differences), wins, ties, losses,
            sum(min(ds)<0 for ds in differences.values()), *medians(differences, form),
            sum(map(len,shares.values())), *medians(shares, form))


def calculate(rows, details=False, remove=()):
    samples = scores(rows)
    scenarios = exclusions(rows)
    if remove:
        if set(remove)-rows[4].keys():
            raise ValueError('Not a published key: '+str(sorted(set(remove)-rows[4].keys())))
        scenarios = {'specified': set(remove)}
    if details:
        scenarios = defaultdict(set)
        for k,row in rows[4].items():
            scenarios['study '+row['study']].add(k)
            scenarios[k].add(k)
    for label,keys in scenarios.items():
        for name, sample in samples.items():
            if label=='reported' or not sample.keys().isdisjoint(keys):
                values = summary(label, name, sample, keys)
                yield dict(zip(HEAD,map(str,values)))


def bootstrap(rows, statistic, draws=4000):
    """Whole-study resampling, selecting studies in sorted string order."""
    rng = Random(20261227)
    names = sorted(rows)
    results = []
    for _ in range(draws):
        sample = (row for key in rng.choices(names,k=len(names)) for row in rows[key])
        value = statistic(sample)
        if value is not None:
            results.append(value)
    results.sort()
    return (len(results), *(show(results[int(q*len(results))]) for q in (.025,.975)))


def intervals(rows):
    samples = scores(rows)
    omitted = exclusions(rows)
    for name in ('reported', 'identity or bounds', 'design or bounds', 'joint', 'joint complete'):
        for sample in ('C same','C other','G matched','G direct','G matched points','G direct points','F'):
            population = defaultdict(list)
            share = sample in ('G matched','G direct')
            for k,(study,d,s) in samples[sample.removesuffix(' points')].items():
                if k not in omitted[name] and (not share or s is not None):
                    population[study].append(s if share else d)
            data = [v for values in population.values() for v in values]
            yield (name,sample,'share' if share else 'difference',len(data),
                   len(population),show(median(data)),*bootstrap(population,median))
        # Resample the union of study IDs so shared studies contribute both groups.
        population = defaultdict(list)
        for relation in ('same','other'):
            for k,(study,d,s) in samples['C '+relation].items():
                if k not in omitted[name]:
                    population[study].append((relation,d))

        def gap(draw):
            by = defaultdict(list)
            for relation,x in draw:
                by[relation].append(x)
            if len(by)==2:
                return median(by['other'])-median(by['same'])
            return None

        data = [v for values in population.values() for v in values]
        yield (name,'C other minus same','difference of medians',len(data),len(population),
               show(gap(data)),*bootstrap(population,gap))


def substitutions(rows, alternatives, form=show):
    """Replace one or more observations without adding another vote for a test.

    The file has two decimals. A text with fewer of them has to round the exact medians, which form=str gives."""
    c,g,f,ref,notes,cells = rows
    sets = defaultdict(list)
    for change in alternatives:
        sets[change['scenario']].append(change)
    base = scores(rows)
    for name, changes in sets.items():
        keys = index(changes)
        if len({r['study'] for r in changes})!=1:
            raise ValueError('Unrelated alternatives in '+name)
        copies = dict(c),dict(g),dict(f)
        for k, change in keys.items():
            if not change['condition'].strip() or not change['place'].strip():
                raise ValueError('Missing condition or location for '+k)
            group = copies['CGF'.index(k[0])]
            original = group[k]
            if original['study']!=change['study']:
                raise ValueError('Different study for '+k)
            a,b = change['first_pct'],change['second_pct']
            other = dict(original,metric=change['metric'])
            if k.startswith('C'):
                if original['score_scale']!='percent' or original['better']!='higher':
                    raise ValueError('Unsupported unit or sign for '+k)
                other.update(pretrained=a,classical=b,fields=change['fields'])
            elif k.startswith('G'):
                other.update(with_pretraining=a,from_scratch=b)
            else:
                other.update(full=a,frozen=b)
            group[k] = other
        alt = scores((*copies,ref,notes,cells))
        for sample,s in alt.items():
            if not (s.keys()|base[sample].keys()).isdisjoint(keys):
                values = summary(name,sample,s,set(),form)
                # Show the change in membership, not an omission count.
                yield (name,sample,len(base[sample]),*values[3:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--csv',action='store_true')
    group.add_argument('--details',action='store_true')
    group.add_argument('--intervals',action='store_true')
    group.add_argument('--alternatives',action='store_true')
    group.add_argument('--omit',nargs='+',metavar='KEY')
    args = parser.parse_args()
    if args.alternatives:
        fields = (*HEAD[:2],'original_n',*HEAD[3:])
        results = substitutions(load(),read(ROOT,'alternatives'))
        w = DictWriter(sys.stdout,fields,lineterminator='\n')
        w.writeheader()
        w.writerows(dict(zip(fields,values)) for values in results)
        return
    if args.intervals:
        fields = ('scenario','sample','statistic','comparisons','studies','median',
                  'valid_draws','lower','upper')
        w = DictWriter(sys.stdout,fields,lineterminator='\n')
        w.writeheader()
        w.writerows(dict(zip(fields,values)) for values in intervals(load()))
        return
    records = load()
    results = calculate(records, args.details, args.omit)
    if args.csv or args.details or args.omit:
        w = DictWriter(sys.stdout,HEAD,lineterminator='\n')
        w.writeheader()
        w.writerows(results)
    else:
        old = read(ROOT,'sensitivity')
        for i, (row, check) in enumerate(zip(old, results, strict=True),1):
            if row!=check:
                raise ValueError(f'Changed result on sensitivity row {i}. Expected {check}')
        print('Verified',len(old),'sensitivity results.')
        for name, computed in (
            ('substitutions',substitutions(records, read(ROOT,'alternatives'))),
            ('intervals',intervals(records))):
            saved = read(ROOT,name)
            for i,(previous, result) in enumerate(zip(saved, computed, strict=True),1):
                if list(previous.values())!=list(map(str,result)):
                    raise ValueError(f'Changed result on {name} row {i}. Expected {result}')
            print('Verified',len(saved),name+' rows.')


if __name__=='__main__':
    main()
