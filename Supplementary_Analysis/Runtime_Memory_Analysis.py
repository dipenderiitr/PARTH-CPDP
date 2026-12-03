import threading
import time
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits
from ._core import METHODS, seed_list, fold_list
from .Stagewise_Runtime import STAGES, fit_profiled
from .Additional_Metrics import evaluate_predictions


class MemorySampler:
    def __init__(self,interval=.02):
        if not np.isfinite(interval) or interval<=0:
            raise ValueError('Sampling interval must be positive')
        self.interval=interval
        self.process=psutil.Process()
        self.lock=threading.Lock()
        self.stop=threading.Event()
        self.stage=None
        self.stage_peaks={}

    def _sample_locked(self):
        rss=self.process.memory_info().rss
        self.peak=max(self.peak,rss)
        if self.stage is not None:
            self.stage_peaks[self.stage]=max(self.stage_peaks.get(self.stage,0),rss)

    def _worker(self):
        while not self.stop.wait(self.interval):
            with self.lock:
                self._sample_locked()

    def __enter__(self):
        self.initial=self.peak=self.process.memory_info().rss
        self.thread=threading.Thread(target=self._worker,daemon=True)
        self.thread.start()
        return self

    def mark(self,stage):
        with self.lock:
            self._sample_locked()
            self.stage=stage
            self._sample_locked()

    def __exit__(self,*args):
        self.stop.set()
        self.thread.join()
        with self.lock:
            self._sample_locked()

    def values(self):
        return {'peak_RSS_MiB':self.peak/1048576,'initial_RSS_MiB':self.initial/1048576,'RSS_increase_MiB':(self.peak-self.initial)/1048576,'sampling_interval_s':self.interval}


def profile_parth(sources,X,seed=0,config=None,numerics='equation',prepare_fold=None,interval=.02):
    with MemorySampler(interval) as memory:
        start=time.perf_counter()
        p,diag,timing,_=fit_profiled(sources,X,seed,config,numerics,prepare_fold=prepare_fold,stage_observer=memory.mark)
        total=time.perf_counter()-start
    result={**diag,**memory.values(),'runtime_s':total,'unallocated_runtime_s':total-sum(timing.values()),'preparation_scope':'callback_and_model' if prepare_fold is not None else 'prepared_arrays_and_model'}
    stages=[{'stage':name,'runtime_s':timing[name],'peak_RSS_MiB':memory.stage_peaks[name]/1048576,'fraction_of_total':timing[name]/total} for name in STAGES]
    return p,result,stages


def profile_baseline(adapter,sources,X,seed,prepare_fold=None,interval=.02):
    with MemorySampler(interval) as memory:
        start=time.perf_counter()
        with threadpool_limits(limits=1):
            if prepare_fold is not None:
                sources,X=prepare_fold()
            p=np.asarray(adapter(sources,X,seed),dtype=float)
            if p.ndim!=1 or len(p)!=len(X) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
                raise ValueError('Baseline adapter must return aligned positive-class probability scores')
        total=time.perf_counter()-start
    return p,{**memory.values(),'runtime_s':total,'preparation_scope':'callback_and_model' if prepare_fold is not None else 'prepared_arrays_and_model'}


def benchmark_runtime_memory(prepared_folds,baseline_adapters,seeds=range(30),config=None,numerics='equation',interval=.02,preparation_callbacks=None,require_all_methods=True):
    folds,seeds=fold_list(prepared_folds),seed_list(seeds)
    adapters=dict(baseline_adapters)
    expected=set(METHODS)-{'PARTH'}
    if not set(adapters).issubset(expected) or (require_all_methods and set(adapters)!=expected) or any(not callable(a) for a in adapters.values()):
        raise ValueError('Supply callable adapters for the requested baseline methods')
    methods=['PARTH']+[m for m in METHODS if m in adapters]
    rows,stage_rows=[],[]
    for family,target,sources,X,y in folds:
        for seed in seeds:
            for method in methods:
                prepare=None if preparation_callbacks is None else preparation_callbacks[(family,target,method)]
                if method=='PARTH':
                    p,diag,stages=profile_parth(sources,X,seed,config,numerics,prepare,interval)
                    stage_rows.extend({'family':family,'target':target,'seed':seed,'numerical_mode':numerics,**s} for s in stages)
                else:
                    p,diag=profile_baseline(adapters[method],sources,X,seed,prepare,interval)
                scores=evaluate_predictions(y,p)
                rows.append({'family':family,'target':target,'seed':seed,'method':method,'PARTH_numerical_mode':numerics,**diag,**scores})
    runs=pd.DataFrame(rows)
    stages=pd.DataFrame(stage_rows)
    fields=['runtime_s','peak_RSS_MiB','initial_RSS_MiB','RSS_increase_MiB']
    by_target=runs.groupby(['family','target','method'],sort=False,as_index=False)[fields].mean()
    overall=by_target.groupby('method',sort=False,as_index=False)[fields].mean()
    overall['n_targets']=len(folds)
    overall['runs_per_target']=len(seeds)
    stage_target=stages.groupby(['family','target','stage'],sort=False,as_index=False)[['runtime_s','peak_RSS_MiB','fraction_of_total']].mean()
    stage_summary=stage_target.groupby('stage',sort=False,as_index=False)[['runtime_s','peak_RSS_MiB','fraction_of_total']].mean()
    parth_total=overall.loc[overall.method=='PARTH','runtime_s'].iloc[0]
    stage_summary['share_of_mean_total_percent']=100*stage_summary.runtime_s/parth_total
    for table in (by_target,overall,stage_target,stage_summary):
        table['PARTH_numerical_mode']=numerics
    return {'Run_results':runs,'By_target':by_target,'Overall':overall,'Stage_runs':stages,'Stage_by_target':stage_target,'Stage_summary':stage_summary}
