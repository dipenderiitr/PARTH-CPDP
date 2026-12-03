from __future__ import annotations

import argparse
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import importlib
import importlib.metadata
import json
import platform
import re
import sys
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from Dataset_Utils import EXPECTED_TARGETS, INVENTORY, load_projects, make_folds
from PARTH import PARTHConfig
from RQ2.RQ2_Experiments import benchmark_rq2
from RQ3.RQ3_Experiments import benchmark_rq3
from RQ4.RQ4_Experiments import benchmark_rq4
from Supplementary_Analysis.Additional_Metrics import benchmark_additional_metrics, evaluate_predictions
from Supplementary_Analysis.Parameter_Sensitivity import benchmark_sensitivity
from Supplementary_Analysis.Performance_Uncertainty import performance_uncertainty
from Supplementary_Analysis.Runtime_Memory_Analysis import benchmark_runtime_memory
from Supplementary_Analysis.Dataset_Family_Analysis import dataset_family_analysis
from Supplementary_Analysis.Dataset_Robustness import dataset_robustness
from Supplementary_Analysis.Negative_Transfer_Analysis import negative_transfer_analysis
from Statistical_Analysis.Statistical_Experiments import analyze_target_results, analyze_run_results
from Statistical_Analysis._core import METHODS, BASELINES

ROOT = Path(__file__).resolve().parent
GROUPS = ('FULL', 'RQ1', 'RQ2', 'RQ3', 'RQ4', 'SENSITIVITY', 'UNCERTAINTY', 'RUNTIME', 'STATS', 'DATA')


def read_reference_scores(path):
    text = Path(path).read_text(encoding='utf-8-sig')
    text = text.split('## RQ1:', 1)[1].split('## RQ2:', 1)[0]
    targets = {t: f for f, t in EXPECTED_TARGETS}
    scores = {}
    for metric in ('AUC', 'MCC', 'G-Mean'):
        section = text.split(f'### Target-Level {metric} Results', 1)[1]
        lines = [line for line in section.splitlines() if line.strip()]
        cells = lambda line: [s.strip().replace('**', '') for s in line.strip().strip('|').split('|')]
        methods = cells(lines[0])[1:]
        if tuple(methods) != METHODS:
            raise ValueError(f'Unexpected method order in README {metric} table')
        seen = set()
        for line in lines[2:]:
            if not line.startswith('|'):
                break
            t, *values = cells(line)
            if t == 'Average':
                break
            if t not in targets or t in seen or len(values) != len(methods):
                raise ValueError(f'Unexpected target row in README: {t}')
            seen.add(t)
            for method, value in zip(methods, values):
                scores.setdefault((targets[t], t, method), {})[metric] = float(value)
        if seen != set(targets):
            raise ValueError(f'Incomplete {metric} table')
    return pd.DataFrame([dict(family=f, target=t, method=m, **v) for (f, t, m), v in scores.items()])


def read_baseline_adapters(path):
    if path is None:
        return {}
    mapping = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(mapping, dict) or set(mapping) != set(BASELINES):
        raise ValueError('Adapter JSON must map all nine exact baseline names to module:function strings')
    adapters = {}
    for name, spec in mapping.items():
        module, sep, function = spec.partition(':')
        if not sep or not module or not function:
            raise ValueError(f'Invalid adapter for {name}: expected module:function')
        adapter = getattr(importlib.import_module(module), function)
        if not callable(adapter):
            raise TypeError(f'Adapter is not callable: {name}')
        adapters[name] = adapter
    return adapters


def load_baseline_records(path, targets, seeds, numerics):
    df = pd.read_csv(path) if Path(path).suffix.lower() == '.csv' else pd.read_excel(path)
    aliases = {'variant': 'method', 'Gmean': 'G-Mean', 'GMean': 'G-Mean'}
    df = df.rename(columns={k:v for k,v in aliases.items() if k in df and v not in df})
    needed = ['family','target','method','seed','AUC','MCC','G-Mean']
    if not set(needed).issubset(df.columns):
        raise ValueError(f'Baseline results require {needed}')
    if 'success' in df and not df.success.eq(True).all():
        raise ValueError('Baseline records include failed runs')
    if 'complete' in df and not df.complete.eq(True).all():
        raise ValueError('Baseline records include incomplete runs')
    if 'numerical_mode' in df and not df.numerical_mode.eq(numerics).all():
        raise ValueError('Baseline record mode differs from the selected comparison mode')
    expected = {(f,t,m,s) for f,t in targets for m in BASELINES for s in seeds}
    keys = ['family','target','method','seed']
    if df.duplicated(keys).any() or set(df[keys].itertuples(index=False,name=None)) != expected:
        raise ValueError('Baseline records must contain exactly the expected nine methods, targets and seeds')
    for m in ('AUC','MCC','G-Mean'):
        df[m] = pd.to_numeric(df[m], errors='raise')
        if not np.isfinite(df[m]).all() or not df[m].between(-1 if m=='MCC' else 0,1).all():
            raise ValueError(f'Invalid baseline {m} values')
    return df[needed].assign(numerical_mode=numerics, record_origin='external_baseline_records')


def table(value):
    if isinstance(value, pd.DataFrame):
        return value
    if isinstance(value, dict):
        if all(isinstance(v, dict) for v in value.values()):
            return pd.DataFrame([{'configuration':k, **v} for k,v in value.items()])
        return pd.DataFrame([value])
    return pd.DataFrame(value)


def save_tables(out, group, tables):
    directory = out / group
    directory.mkdir(parents=True, exist_ok=True)
    for key, value in tables.items():
        name = re.sub(r'[^A-Za-z0-9_.-]+', '_', key)
        table(value).to_csv(directory / f'{name}.csv', index=False)


def package_versions():
    result = {}
    for name in ('numpy','pandas','scipy','scikit-learn','threadpoolctl','psutil','openpyxl','XlsxWriter','xlrd','torch'):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')


def execute(args, out):
    status = {}
    manifest = dict(started_utc=datetime.now(timezone.utc).isoformat(), arguments=vars(args), python=sys.version, platform=platform.platform(), processor=platform.processor(), versions=package_versions(), numerical_mode=args.numerics, configuration=asdict(PARTHConfig()), status=status, origin='new_execution_not_archived_results')
    def save_manifest():
        write_json(out / 'run_manifest.json', manifest)
    def phase(name, fn):
        print(f'Running {name}', flush=True)
        status[name] = 'running'
        save_manifest()
        try:
            value = fn()
            save_tables(out, name, value)
            failures = value.get('Failures', value.get('failures', []))
            if len(failures):
                raise RuntimeError(f'{name}: {len(failures)} failed records; see output tables')
        except BaseException as exc:
            status[name] = f'failed: {type(exc).__name__}: {exc}'
            (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
            save_manifest()
            raise
        status[name] = 'completed'
        save_manifest()
        return value
    save_manifest()
    if args.reference_stats:
        df = read_reference_scores(args.readme)
        manifest['origin'] = 'README_displayed_target_means_not_new_predictions'
        phase('REFERENCE_STATS', lambda: analyze_target_results(df, EXPECTED_TARGETS))
        phase('REFERENCE_DATA', lambda: {'By_family':dataset_family_analysis(df), **dataset_robustness(df)})
        return
    groups = tuple(dict.fromkeys(s.strip().upper() for s in args.groups.split(',') if s.strip()))
    if not groups or not set(groups).issubset(GROUPS):
        raise ValueError(f'Choose groups from {GROUPS}')
    if args.seeds < 1 or args.seed_start < 0 or args.seed_start + args.seeds > 4000000:
        raise ValueError('Invalid seed range')
    seeds = tuple(range(args.seed_start, args.seed_start + args.seeds))
    targets = list(EXPECTED_TARGETS)
    if args.target:
        wanted = set(args.target)
        targets = [(f,t) for f,t in targets if f'{f}/{t}' in wanted]
        if len(targets) != len(wanted):
            raise ValueError('Use exact family/project target identifiers from README')
    if 'UNCERTAINTY' in groups and (len(seeds)<2 or len(targets)<2):
        raise ValueError('Uncertainty requires at least two seeds and two targets')
    if 'DATA' in groups and len(targets)!=24 and not args.parth_only:
        raise ValueError('Dataset robustness requires all 24 targets')
    if 'STATS' in groups and len(targets)<2 and not args.parth_only:
        raise ValueError('Paired statistical tests require at least two targets')
    adapters = read_baseline_adapters(args.baseline_adapters)
    if args.parth_only and (adapters or args.baseline_results):
        raise ValueError('Do not supply baseline inputs with --parth-only')
    if adapters and args.baseline_results:
        raise ValueError('Choose either baseline adapters or external baseline results')
    comparative = set(groups).intersection(('RQ1','STATS','DATA'))
    if comparative and not args.parth_only and not (adapters or args.baseline_results):
        raise ValueError('Comparative analyses require --baseline-adapters or --baseline-results; use --parth-only for PARTH experiments alone')
    if 'RUNTIME' in groups and not args.parth_only and not adapters:
        raise ValueError('New ten-method runtime profiling requires baseline adapters; archived scores cannot supply runtime measurements')
    manifest.update(seeds=seeds,targets=targets,groups=groups,full_benchmark_scope=(len(targets)==24 and seeds==tuple(range(30)) and not args.allow_metadata_mismatch),baseline_adapter_contract='adapter(sources, target_features, seed) returns aligned scores in [0,1] with intended decisions at 0.5',baseline_preparation='common source-fitted imputation and variance filtering; adapter-specific internal operations',metadata_validation=not args.allow_metadata_mismatch)
    save_manifest()
    projects = load_projects(args.root,args.manifest,strict_metadata=not args.allow_metadata_mismatch)
    folds, rq4_folds, callbacks, audit = make_folds(projects,targets)
    save_tables(out,'DATASET_INVENTORY',{'Projects':[p.audit for p in projects],'Folds':audit})
    expected = [(f,t) for f,t,*_ in folds]
    full = None
    rq1 = None
    def predictions(family,target,seed,mode,y,p,diag):
        directory = out / 'FULL' / 'predictions' / family / target
        directory.mkdir(parents=True,exist_ok=True)
        pd.DataFrame({'row_index':np.arange(len(y)),'y_true':y,'y_score':p,'y_pred':(p>=.5).astype(int)}).to_csv(directory/f'seed_{seed}.csv.gz',index=False,compression='gzip')
        write_json(directory/f'seed_{seed}_transport.json',diag)
    if set(groups).intersection(('FULL','RQ1','STATS','DATA','UNCERTAINTY')):
        full = phase('FULL', lambda: benchmark_additional_metrics(folds,seeds,numerics=args.numerics,prediction_sink=predictions))
    if comparative:
        if args.parth_only:
            for name in sorted(comparative):
                status[name] = 'not executed: explicitly requested PARTH-only mode'
            save_manifest()
        else:
            def compare():
                parth = pd.DataFrame(full['Run_results']).assign(method='PARTH',record_origin='new_PARTH_predictions')
                if args.baseline_results:
                    baselines = load_baseline_records(args.baseline_results,expected,seeds,args.numerics)
                else:
                    rows=[]
                    for f,t,s,X,y in folds:
                        for seed in seeds:
                            for method, adapter in adapters.items():
                                with threadpool_limits(limits=1):
                                    p = np.asarray(adapter([(a.copy(),b.copy()) for a,b in s], X.copy(), seed),dtype=float)
                                rows.append(dict(family=f,target=t,seed=seed,method=method,numerical_mode=args.numerics,record_origin='new_baseline_predictions',**evaluate_predictions(y,p)))
                    baselines=pd.DataFrame(rows)
                runs=pd.concat([parth,baselines],ignore_index=True)
                from Statistical_Analysis._core import aggregate_runs
                means=aggregate_runs(runs,expected,seeds)
                return {'Run_results':runs,'By_target':means,'Overall':means.groupby('method',sort=False,as_index=False)[['AUC','MCC','G-Mean']].mean()}
            rq1=phase('RQ1',compare)
    if 'RQ2' in groups:
        phase('RQ2',lambda:benchmark_rq2(folds,seeds,numerics=args.numerics))
    if 'RQ3' in groups:
        phase('RQ3',lambda:benchmark_rq3(folds,seeds,numerics=args.numerics))
    if 'RQ4' in groups:
        rq4=phase('RQ4',lambda:benchmark_rq4(rq4_folds,seeds,numerics=args.numerics))
        phase('NEGATIVE_TRANSFER',lambda:negative_transfer_analysis(rq4['By_target'],displayed_precision=2))
    if 'SENSITIVITY' in groups:
        phase('SENSITIVITY',lambda:benchmark_sensitivity(folds,seeds,numerics=args.numerics))
    if 'UNCERTAINTY' in groups:
        phase('UNCERTAINTY',lambda:performance_uncertainty(full['Run_results'],expected,seeds))
    if 'RUNTIME' in groups:
        preparation={(f,t,m):callbacks[f,t] for f,t in expected for m in ('PARTH',*adapters)}
        phase('RUNTIME',lambda:benchmark_runtime_memory(folds,adapters,seeds,numerics=args.numerics,preparation_callbacks=preparation,require_all_methods=not args.parth_only))
    if 'STATS' in groups and rq1 is not None:
        phase('STATS',lambda:analyze_run_results(rq1['Run_results'],expected,seeds))
    if 'DATA' in groups and rq1 is not None:
        phase('DATA',lambda:{'By_family':dataset_family_analysis(rq1['By_target']),**dataset_robustness(rq1['By_target'])})


def main():
    parser=argparse.ArgumentParser(description='PARTH replication workflow. New executions and README-derived statistics are stored separately.')
    parser.add_argument('--root',type=Path,default=ROOT/'Full Dataset-PARTH')
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT/'PARTH_Run_Outputs')
    parser.add_argument('--groups',default=','.join(GROUPS))
    parser.add_argument('--seeds',type=int,default=30)
    parser.add_argument('--seed-start',type=int,default=0)
    parser.add_argument('--numerics',choices=['equation','original'],default='equation')
    parser.add_argument('--target',action='append',help='Exact family/project; repeat to select multiple targets')
    parser.add_argument('--baseline-adapters',type=Path,help='JSON mapping of nine method names to importable module:function adapters')
    parser.add_argument('--baseline-results',type=Path,help='External run-level baseline CSV/XLSX; cannot replace runtime profiling')
    parser.add_argument('--parth-only',action='store_true')
    parser.add_argument('--allow-metadata-mismatch',action='store_true',help='Explicit diagnostic use only; not the manuscript benchmark')
    parser.add_argument('--reference-stats',action='store_true',help='Regenerate statistics only from README displayed RQ1 target means')
    parser.add_argument('--readme',type=Path,default=ROOT/'README.md')
    args=parser.parse_args()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=args.out/('reference_'+stamp if args.reference_stats else args.numerics+'_'+stamp)
    out.mkdir(parents=True,exist_ok=False)
    print(f'Output directory: {out}',flush=True)
    try:
        execute(args,out)
    except BaseException:
        if not (out/'failure.txt').exists():
            (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
    print(f'Completed requested workflow: {out}',flush=True)


if __name__=='__main__':
    main()
