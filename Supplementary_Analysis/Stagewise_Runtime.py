import time
import warnings
import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from PARTH import (PARTHConfig, discover_project_contexts, project_aware_context_masses, context_cost_matrix, effective_ot_regularization, exact_transport, entropic_partial_transport, reciprocal_relations, compute_context_alignment, make_incidence, hypergraph_propagate_features, equation_training_weights, source_training_weights, make_gradient_boosting)
from RQ2._core import prepare_inputs

STAGES = ('Preprocessing', 'Context construction', 'Mass and cost computation', 'Optimal transport', 'Reciprocal matching', 'Alignment', 'Incidence construction', 'Propagation', 'Weight computation', 'Classifier training', 'Prediction')


def fit_profiled(source_projects, target_features, seed=0, config=None, numerics='equation', context_factor=1., prepare_fold=None, stage_observer=None):
    cfg = config or PARTHConfig()
    cfg.validate()
    if numerics not in ('equation', 'original') or not np.isfinite(context_factor) or context_factor <= 0:
        raise ValueError('Invalid numerical mode or context factor')
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('Invalid seed')
    timing = {}
    start = time.perf_counter()
    def begin(name):
        if stage_observer is not None:
            stage_observer(name)
        return time.perf_counter()
    def end(name, started):
        timing[name] = time.perf_counter() - started
    with threadpool_limits(limits=1):
        t = begin(STAGES[0])
        if prepare_fold is not None:
            source_projects, target_features = prepare_fold()
        X, ys, blocks = prepare_inputs(list(source_projects), target_features, cfg, numerics)
        ns = len(ys)
        if seed * 1009 + max(104729, (len(blocks)-1)*7919+23) >= 2**32:
            raise ValueError('Derived K-means seed exceeds supported range')
        end(STAGES[0], t)
        t = begin(STAGES[1])
        sc = []
        for bi, block in enumerate(blocks):
            sc.extend(discover_project_contexts(X, np.arange(block['start'], block['end']), 'source', block['project'], seed*1009+bi*7919+23, cfg.kmeans_n_init, len(sc), context_factor))
        tc = discover_project_contexts(X, np.arange(ns,len(X)), 'target', 'target', seed*1009+104729, cfg.kmeans_n_init, len(sc), context_factor)
        end(STAGES[1], t)
        t = begin(STAGES[2])
        a,b = project_aware_context_masses(sc,tc,cfg.gamma)
        D = cdist(np.vstack([c.centroid for c in sc]), np.vstack([c.centroid for c in tc]), 'sqeuclidean') if numerics == 'equation' else context_cost_matrix(sc,tc)
        eps = effective_ot_regularization(D,cfg)
        end(STAGES[2],t)
        t = begin(STAGES[3])
        if numerics == 'equation':
            plan,ot = exact_transport(a,b,D,cfg.transported_mass,eps,cfg)
        else:
            plan,ot = entropic_partial_transport(a,b,D,cfg.transported_mass,eps,cfg.ot_max_iter,cfg.ot_tolerance,cfg.delta)
        residual = max(0.,float(np.max(plan.sum(axis=1)-a)),float(np.max(plan.sum(axis=0)-b)),abs(float(plan.sum())-cfg.transported_mass))
        if not np.isfinite(plan).all() or np.any(plan<0):
            raise FloatingPointError('Invalid transport plan')
        if residual>1e-8:
            if numerics=='equation':
                raise FloatingPointError(f'Infeasible transport plan: {residual:.3g}')
            warnings.warn(f'Original numerical mode: transport constraints violated (residual={residual:.3g})',RuntimeWarning)
        end(STAGES[3],t)
        t = begin(STAGES[4])
        R,Q,pairs = reciprocal_relations(plan,a,b,cfg.reciprocal_top_l,cfg.rho,cfg.delta)
        end(STAGES[4],t)
        t = begin(STAGES[5])
        Xa,confidence,_ = compute_context_alignment(X,sc,tc,a,Q,pairs,cfg.alignment_alpha,cfg.delta)
        end(STAGES[5],t)
        t = begin(STAGES[6])
        edges = [c.members for c in sc+tc]
        weights = [1.]*len(edges)
        for i,j in pairs:
            if R[i,j]>0:
                edges.append(np.concatenate([sc[i].members,tc[j].members]))
                weights.append(float(R[i,j]))
        H,w,incidence = make_incidence(len(Xa),edges,weights)
        end(STAGES[6],t)
        t = begin(STAGES[7])
        Z = hypergraph_propagate_features(Xa,H,w,cfg.hops)
        end(STAGES[7],t)
        t = begin(STAGES[8])
        if numerics=='equation':
            sw=equation_training_weights(ys,sc,confidence,blocks,cfg)
            sw=sw*ns/sw.sum()
        else:
            sw=source_training_weights(ys,sc,confidence,blocks,cfg)
            sw=np.maximum(sw,cfg.delta)
            sw=ns*sw/(sw.sum()+cfg.delta)
        if not np.isfinite(Z).all() or not np.isfinite(sw).all() or np.any(sw<=0):
            raise FloatingPointError('Invalid classifier inputs')
        end(STAGES[8],t)
        t = begin(STAGES[9])
        model=make_gradient_boosting(seed)
        model.fit(Z[:ns],ys,sample_weight=sw)
        end(STAGES[9],t)
        t = begin(STAGES[10])
        p=model.predict_proba(Z[ns:])[:,list(model.classes_).index(1)]
        if not np.isfinite(p).all():
            raise FloatingPointError('Invalid target probabilities')
        end(STAGES[10],t)
    total=time.perf_counter()-start
    if stage_observer is not None:
        stage_observer(None)
    return p, {**ot, **incidence, 'numerical_mode':numerics, 'ot_residual':residual, 'ot_feasible_1e_8':residual<=1e-8, 'ot_epsilon_effective':eps, 'context_factor':context_factor, 'n_source_contexts':len(sc), 'n_target_contexts':len(tc), 'n_relations':len(pairs)}, timing, total
