from dataclasses import asdict, replace
from PARTH import PARTHConfig
from .Stagewise_Runtime import fit_profiled
from .Additional_Metrics import evaluate_predictions
from ._core import seed_list, fold_list, complete_aggregate

GRID = {'gamma':(0.,.25,.5,.75,1.), 'transported_mass':(.4,.6,.8,.9,1.), 'ot_epsilon':(.0125,.025,.05,.1,.2), 'reciprocal_top_l':(1,2,3,4,5), 'rho':(0.,.05,.1,.2,.3), 'alignment_alpha':(0.,.25,.5,.75,1.), 'eta_min':(.1,.25,.5,.75,1.), 'context_factor':(.5,.75,1.,1.5,2.)}


def configurations():
    default=PARTHConfig()
    return [(key,value,1. if key=='context_factor' else getattr(default,key),default if key=='context_factor' else replace(default,**{key:value}),value if key=='context_factor' else 1.) for key,values in GRID.items() for value in values]


def run_sensitivity(source_projects,target_features,seed=0,numerics='equation'):
    sources=list(source_projects)
    cache,results={},[]
    for key,value,default,cfg,factor in configurations():
        identity=(cfg,factor)
        reused=identity in cache
        if not reused:
            p,diag,_,_=fit_profiled(sources,target_features,seed,cfg,numerics,factor)
            cache[identity]=p,diag
        p,diag=cache[identity]
        results.append((key,value,default,p.copy(),{**diag,'configuration_reused':reused,**{f'cfg_{k}':v for k,v in asdict(cfg).items()}}))
    return results


def benchmark_sensitivity(prepared_folds,seeds=range(30),numerics='equation'):
    folds,seeds=fold_list(prepared_folds),seed_list(seeds)
    rows=[]
    for family,target,sources,X,y in folds:
        for seed in seeds:
            for key,value,default,p,diag in run_sensitivity(sources,X,seed,numerics):
                rows.append({'family':family,'target':target,'seed':seed,'parameter':key,'value':value,'default':default,**diag,**evaluate_predictions(y,p)})
    targets,overall=complete_aggregate(rows,[(f,t) for f,t,*_ in folds],seeds,('parameter','value','default'),expected_groups=[(k,v,d) for k,v,d,_,_ in configurations()])
    for metric in ('AUC','MCC','G-Mean'):
        baseline=overall.loc[overall.value==overall.default].set_index('parameter')[metric]
        overall[f'delta_{metric}']=overall[metric]-overall.parameter.map(baseline)
    return {'Run_results':rows,'By_target':targets,'Overall':overall}
