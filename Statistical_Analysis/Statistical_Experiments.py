import pandas as pd
from ._core import target_scores, aggregate_runs
from .Friedman_Test import friedman_test
from .Wilcoxon_BH_Test import wilcoxon_bh_test
from .Effect_Size import effect_sizes
from .Paired_Performance import paired_performance
from .Performance_Summary import performance_summary


def analyze_target_results(rows, expected_targets=None, alpha=0.05, score_decimals=2, wilcoxon_difference_decimals=None, paired_difference_decimals=2):
    original = target_scores(rows, expected_targets, None)
    df = target_scores(original, expected_targets, score_decimals)
    results = {'Target_means_original':original, 'Target_means_analyzed':df}
    results.update(friedman_test(df,alpha,None))
    results['Wilcoxon_BH'] = wilcoxon_bh_test(df,alpha,None,wilcoxon_difference_decimals)
    results['Effect_sizes'] = effect_sizes(df,None)
    results.update(paired_performance(df,None,paired_difference_decimals))
    results.update(performance_summary(df,None))
    results['Table_IV'] = results['Wilcoxon_BH'].merge(results['Effect_sizes'],on=['metric','baseline','n_targets'],validate='one_to_one')
    results['Table_IV']['display'] = [f'{a:.2f}-{m}; {p:.2e}' for a,m,p in zip(results['Table_IV'].A12_display,results['Table_IV'].magnitude,results['Table_IV'].BH_p)]
    results['Settings'] = pd.DataFrame([dict(alpha=alpha,score_decimals=score_decimals,wilcoxon_difference_decimals=wilcoxon_difference_decimals,paired_difference_decimals=paired_difference_decimals,correction='BH within metric',wilcoxon_method='asymptotic',continuity_correction=False,zero_method='wilcox',effect_magnitude_decimals=2)])
    if 'numerical_mode' in df:
        for table in results.values():
            table['numerical_mode']=df.numerical_mode.iloc[0]
    return results


def analyze_run_results(rows, expected_targets, seeds=range(30), **kwargs):
    expected_targets=tuple(expected_targets)
    means=aggregate_runs(rows,expected_targets,seeds)
    return analyze_target_results(means,expected_targets,**kwargs)
