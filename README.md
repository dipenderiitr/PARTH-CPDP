# PARTH: Project-Aware Reciprocal Transport Hypergraphs for Multi-Source Cross-Project Defect Prediction

This repository is the companion replication material for **PARTH (Project-Aware Reciprocal Transport Hypergraph)**, a multi-source cross-project defect prediction (CPDP) framework.

PARTH is designed for settings in which a target software project has little or no labeled defect information and prediction knowledge must be transferred from multiple labeled source projects. Instead of treating all source projects or all source instances equally, PARTH preserves source-project identity and models both source and target projects through local contexts. It balances the contribution of different source projects, identifies mutually supported source--target context relationships using reciprocal partial transport, adapts reliable source contexts toward the target, and represents the resulting local and cross-project relationships through a weighted hypergraph. Project-, class-, and confidence-aware source-instance weights are then used during classifier training. Target labels are withheld during model construction and prediction; they are accessed only for final evaluation and explicitly identified retrospective diagnostics.

---

## About this replication material

*Project-Aware Reciprocal Transport Hypergraphs for Multi-Source Cross-Project Defect Prediction*, Dipender Singh and Sandeep Kumar. Repository: <https://github.com/dipenderiitr/PARTH-CPDP>.

The manuscript defines the primary methodology and results; the author response describes the supplementary analyses. The tables in this document retain those reported results. Statistics labeled **recomputed** are calculated from the displayed two-decimal target-level RQ1 scores, rather than from new prediction runs.

**Replication status.** This document consolidates the scientific results, experiment specifications and instructions for the supplied standalone runner. The directory layout is the recommended release layout.

### Navigation

- [Replication workflow and configuration](#replication-workflow-and-configuration)
- [PARTH framework](#parth-framework)
- [Datasets and metric dictionaries](#details-of-datasets)
- [RQ1: Comparative evaluation](#rq1-comparison-with-existing-cpdp-methods)
- [RQ2: Component analysis](#rq2-contribution-of-parth-components)
- [RQ3: Context prioritization](#rq3-confidence-based-source-context-prioritization)
- [RQ4: Multi-source effectiveness](#rq4-multi-source-effectiveness)
- [Supplementary parameter sensitivity](#supplementary-parameter-sensitivity)
- [Additional evaluation metrics](#additional-evaluation-metrics)
- [Computational evaluation](#computational-evaluation)
- [Reviewer evidence map and release verification](#reviewer-evidence-map-and-reproducibility-checks)

## Replication workflow and configuration

### Repository organization

Use the following directory layout when assembling the release. The `Full Dataset-PARTH` name matches the supplied runner's default discovery path.

```text
PARTH-CPDP/
├── README.md
├── PARTH_All_Experiments.py
├── Full Dataset-PARTH/
│   ├── JIRA/                # nine prepared project files
│   ├── Kamei/               # three prepared project files
│   ├── AEEEM/               # five prepared project files
│   └── PROMISE/             # seven prepared project files
├── PARTH/                   # core implementation
├── RQ1/                     # nine external baseline Python implementations
├── RQ2/                     # component, weighting and classifier controls
├── RQ3/                     # ranking, matching and diagnostic experiments
├── RQ4/                     # source budgets and GB pooling controls
├── Supplementary_Analysis/  # sensitivity, metrics, uncertainty and profiling
├── configs/                 # dataset manifest and experiment configurations
```


### Installation and execution

The experiments were implemented in Python using PyTorch and scikit-learn and executed via Visual Studio Code on a Windows 11 workstation equipped with an AMD Ryzen 9 9950X CPU and 64 GB RAM. The supplied standalone PARTH runner uses NumPy, pandas, SciPy and scikit-learn; it contains its own numerical OT solver and does not directly import PyTorch or POT. PyTorch is part of the study's reported software environment, rather than a requirement of this standalone runner. Python 3.10 or later is recommended by the supplied code; this is a compatibility recommendation, not an assertion about the exact historical Python version.

From a Windows PowerShell terminal (including the VS Code integrated terminal):

```powershell
git clone https://github.com/dipenderiitr/PARTH-CPDP.git
cd PARTH-CPDP
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy pandas scipy scikit-learn xlsxwriter openpyxl psutil threadpoolctl
```

For legacy `.xls` inputs, install `xlrd` as well. Baseline scripts may require PyTorch or other method-specific packages. Install those according to their actual imports and platform requirements. Linux/macOS users can activate the virtual environment with `source .venv/bin/activate`.

For an independently created environment, record the installed package versions with `python --version` and `python -m pip freeze`. The supplied runner also exports Python, NumPy, pandas, SciPy and scikit-learn versions in `run_manifest.json`. Exact historical versions and accelerator usage are not documented in the supplied materials; newly installed versions must not be represented as historical ones.

| Execution stage | Inputs | Required outputs |
|---|---|---|
| Dataset preparation | Exact 24 project files, label mapping, metric manifest | Verified instance counts, aligned feature schema and label counts |
| RQ1 | Same within-family splits, method configurations, 30 seeds | Target-level and run-level AUC/MCC/G-Mean, comparison statistics |
| RQ2 | Original PARTH and 25 configurations | Component/weighting/representation/classifier results and Figure 2 |
| RQ3 | Original PARTH, retention budgets, ranking/matching controls | Figure 3, Table V, post-hoc diagnostic summaries |
| RQ4 | Within-family MMD rankings, K budgets, pooling controls | Table VI |
| Supplementary | Fixed one-factor sweeps, predictions, benchmark traces | Sensitivity table, AP/precision/recall/FPR, uncertainty, runtime and memory |
| Post-processing | Saved target and run results | All summary tables, rank statistics, effect sizes, family/subset analyses |

#### Standalone PARTH runner: commands and outputs

Save the supplied standalone code as `PARTH_All_Experiments.py` in the repository root. The following commands use its actual CLI.

```powershell
# Display options and run a tiny synthetic self-test.
python PARTH_All_Experiments.py --help
python PARTH_All_Experiments.py --self-test

# Run complete PARTH using the supplied original numerical implementation.
python PARTH_All_Experiments.py --root "Full Dataset-PARTH" --out "PARTH_Revision_Results" --groups FULL --seeds 30 --numerics original

# Run the equation-checked PARTH suite (separate numerical mode).
python PARTH_All_Experiments.py --root "Full Dataset-PARTH" --out "PARTH_Revision_Results" --groups FULL,RQ2,RQ3,RQ4,RQ5,RQ6,DATA,STATS --seeds 30 --numerics equation
```

For a reduced test on the real dataset, add `--smoke` (one seed and reduced sensitivity grid). This is not a manuscript-level experiment. To export scores for every configuration, add `--all-predictions`. To run a selected group, change `--groups` to `RQ2`, `RQ3`, `RQ4`, `RQ5`, `RQ6`, `DATA`, or `STATS`; the runner always runs or reuses `FULL`. Its internal `RQ5` and `RQ6` group names identify supplementary sensitivity and computational experiments, not additional research questions in the manuscript.

For comparative statistics after running the external baseline scripts, combine their run-level records into a CSV or Excel file with the following required columns:

```text
family,target,variant,seed,AUC,MCC,Gmean
```

Optional columns include `AP,Precision,Recall,FPR,runtime_s,peak_rss_mb,success`. Use the exact benchmark target identifiers and one row per family/target/baseline/seed. Do not include PARTH rows in this external file. Once such a file has actually been generated (the example filename is a suggested name), invoke:

```powershell
python PARTH_All_Experiments.py --root "Full Dataset-PARTH" --out "PARTH_Revision_Results" --groups FULL,STATS --seeds 30 --numerics equation --baseline-results "RQ1/baseline_run_results.csv"
```

Use the corresponding original numerical mode instead if that is the intended comparison; the archival scores must remain separate. Exact baseline execution commands depend on the individual Python implementations.

| Runner group | Generated workbook |
|---|---|
| FULL | `Full_PARTH_Results.xlsx` |
| RQ2 | `RQ2_Results.xlsx` |
| RQ3 | `RQ3_Results.xlsx` |
| RQ4 | `RQ4_Results.xlsx` |
| RQ5 | `Sensitivity_and_Robustness_Results.xlsx` |
| RQ6 | `Runtime_and_Memory_Results.xlsx` |
| DATA | `Dataset_Analysis_Results.xlsx` |
| STATS | `Statistical_Analysis_Results.xlsx` |

The runner stores outputs in a fingerprinted checkpoint directory below `--out`. It exports `run_manifest.json`, `run_manifest_history.jsonl`, `Execution_Manifest_and_Audit.xlsx`, `checkpoint.sqlite`, and compressed prediction files (`predictions/*.csv.gz`) for full runs and dataset scenarios by default. The prediction files contain `row_index,y_true,y_score,y_pred`. The group workbooks include `Overall`, `By_family`, `By_target`, `Run_results` and `Failures`, plus group-specific diagnostic sheets. `--resume-from` accepts an exact prior output folder with a compatible checkpoint database. Successful cached runs are reused; failures are retried. A nonzero exit code indicates failed execution.

### Common evaluation protocol

- Homogeneous, transductive CPDP: target features are available as an unlabeled batch; target labels are withheld throughout fitting, adaptation, selection and prediction.
- Leave one project out **within each family**, using all other projects in that family as sources unless a specified control restricts them. There are 24 target tasks: 9 JIRA, 3 Kamei, 5 AEEEM, 7 PROMISE.
- Thirty repetitions per target; report each target's mean, then macro-average the 24 target means with equal target weight. Preserve actual seed identifiers and failed-run records. The supplied standalone runner defaults to base seeds 0–29 (`--seeds 30`), used for classifier `random_state`; source K-means uses `1009 × seed + 7919 × block_index + 23` (zero-based source block index), target K-means uses `1009 × seed + 104729`. The runner exports its seed sequence in `run_manifest.json`; confirm the archived results and all baselines used the intended seed schedule.
- Same target tasks, repetitions and evaluation measures across comparison methods; baseline-specific internal preprocessing and model settings are preserved or documented if adapted.
- Original classifier: scikit-learn `GradientBoostingClassifier` with default settings (100 estimators); fixed binary decision threshold 0.5, no target-label tuning. RF/LR are controlled alternatives only. No synthetic samples are introduced during PARTH preprocessing, context discovery, transport, alignment or representation; imbalance is addressed using training weights.
- Report performance summaries to two decimals; manuscript-specific three-decimal quantities and diagnostic/statistical values retain their useful precision. Aggregate from original values where available; do not infer unrounded scores from rounded tables. Relative improvements and retention ratios use the displayed two-decimal means where stated.

### Fixed PARTH configuration

| Parameter | Default | Role |
|---|---|---|
| Context rule | `min(n, max(2, ceil(log2(n))))` | Independent project-wise K-means (Eq. 4) |
| Context factor | 1.0 | Original logarithmic rule; varied only in sensitivity |
| Context mass exponent γ | 0.5 | Moderates context-size effects within each source project |
| Transported mass mOT | 0.8 | Partial transport |
| OT regularization setting | 0.05 | Historical implementation summary: relative to median positive context-cost scale; verify executed solver convention |
| Reciprocal top-L | 2 | Mutual ranking constraint |
| Minimum support ρ | 0.1 | Reject weak normalized support |
| Alignment α | 1.0 | Maximum translation factor |
| Confidence floor ηmin | 0.1 | Nonzero weights for unsupported contexts |
| Propagation | 2 steps | Concatenate X, SX and S²X |
| Classifier | Gradient Boosting | Default GB parameters; record library version and seed |
| Classification threshold | 0.5 | Fixed across target tasks |


### Methodological implementation specification (Sections III-A–H)

1. Retain common software metrics within the family; remove identifiers, text and fields encoding defect outcomes. Fit missing-value medians and zero-variance filtering on pooled sources only. Apply the same fitted transformations to target features. Fit mean and variance with each source project contributing equal total mass (Eq. 3); use the same transform for all source and target projects.
2. Independently cluster every project with the size-adaptive K-means rule; preserve project and context membership. Each source context has mass proportional to its size raised to γ within its source, normalized to total 1/M per project. Target masses follow empirical context proportions (Eq. 6). This is equal **available** mass, not equal realized transport participation.
3. Use squared centroid distances and a single entropy-regularized partial coupling with row sums ≤ source mass, column sums ≤ target mass, and total mass mOT (Eqs. 7–8). Validate nonnegativity, finite values and marginal feasibility. Compute $R_{ij}=\Pi_{ij}/\sqrt{(a_i+\delta)(b_j+\delta)}$ and $Q_{ij}=\Pi_{ij}R_{ij}$. Retain mutual top-L pairs above ρ (Eqs. 9–10). This is not two independently estimated directional plans.
4. Compute target barycenters using retained Q and confidence as retained Q mass divided by available source mass. Translate all instances of a source context by the same $\alpha c_i(\beta_i-\mu_i^s)$; unmatched contexts are unchanged (Eqs. 11–13). Example: masses 0.20 and 0.25, coupling 0.12 give R≈0.54 and c≈0.32 for a sole retained relation. Translation preserves within-context geometry.
5. Build unit-weight local hyperedges and cross-domain hyperedges weighted by R, not Q. Use sparse binary incidence H, edge weights W, node and edge degrees Dv/De; $S=D_v^{-1/2}HWD_e^{-1}H^TD_v^{-1/2}$ and $Z=[X,SX,S^2X]$ (Eqs. 14–18). Compute via sparse products without materializing dense S. The normalized operator is equivalent to propagation on the corresponding weighted graph; the incidence formulation directly represents context relations.
6. Define $g_r=\eta_{min}+(1-\eta_{min})c_{i(r)}$. For project p and observed class y, distribute $n_s/(M|Y_p|)$ among its instances in proportion to g (Eqs. 19–21). Every source project has equal total training weight and each observed class within a project has equal weight; confidence redistributes weight within the project/class group. Train GB on source Z and source labels, predict probabilities for target Z (Eq. 22).

Target labels are never used in these stages. Context support reflects feature geometry, not correctness of source labels. Source-label noise may affect weights and classifier training; incremental arrival of target modules may require recomputing transductive representations. Heterogeneous metric-space transfer is outside the tested scope.

### Evaluation measures

AUC is ROC area using prediction scores. MCC = $(TP\times TN-FP\times FN)/\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}$ (Eq. 25). G-Mean is $\sqrt{TP/(TP+FN)\times TN/(TN+FP)}$ (Eq. 26). AP is average precision from probability rankings, not trapezoidal PR-AUC; precision = TP/(TP+FP), recall = TP/(TP+FN), FPR = FP/(FP+TN). Compute threshold-dependent measures at 0.5 for PARTH, assigning label 1 when the predicted score is at least 0.5. In the supplied runner, precision with no predicted positives, recall with no positives, and specificity/FPR with no negatives return 0; AUC and AP return NaN for a single-class target.

---

## PARTH Framework

The main stages of PARTH are:

1. **Project-wise preprocessing**  
   Shared software metrics are retained and source-based preprocessing is applied consistently to the source and target projects.

2. **Local context discovery**  
   Each source project and the unlabeled target project are independently divided into local contexts while preserving project identity.

3. **Project-aware reciprocal transfer**  
   Project-aware partial transport controls source-project contribution, leaves unsupported source knowledge unmatched, and retains source--target context relations supported from both sides.

4. **Confidence-guided alignment**  
   Reliable source contexts are adapted toward compatible target regions according to their learned transfer confidence.

5. **Transport-hypergraph representation**  
   Local context relations and reliable cross-project relations are represented through a weighted hypergraph to obtain propagated instance representations.

6. **Context-aware defect prediction**  
   A Gradient Boosting classifier is trained using project-, class-, and confidence-aware source-instance weights.

---

## Details of Datasets

1. **AEEEM:** M. D’Ambros, M. Lanza and R. Robbes, “Evaluating defect prediction approaches: a benchmark and an extensive comparison,” *Empirical Software Engineering*, 17, 531–577, 2012 (reference [36]).

2. **JIRA:** S. Yatish, J. Jiarpakdee, P. Thongtanunam and C. Tantithamthavorn, “Mining software defects: Should we consider affected releases?” *ICSE*, 654–665, 2019 (reference [34]).

3. **PROMISE:** T. Menzies, R. Krishna and D. Pryor, “The PROMISE repository of empirical software engineering data,” 2015, <http://openscience.us/repo> (reference [37]).

4. **Kamei:** Y. Kamei et al., “A large-scale empirical study of just-in-time quality assurance,” IEEE Transactions on Software Engineering, 39(6), 757–773 (reference [35] in the manuscript).

## Metrics Details of AEEEM Dataset
| **Abbreviation**                   | **Description**                                                                    |
| ---------------------------------- | ---------------------------------------------------------------------------------- |
| ck\_oo\_wmc                        | Weighted method count                                                              |
| ck\_oo\_dit                        | Depth of inheritance tree                                                          |
| ck\_oo\_rfc                        | Response for class                                                                 |
| ck\_oo\_noc                        | Number of children                                                                 |
| ck\_oo\_cbo                        | Coupling between objects                                                           |
| ck\_oo\_lcom                       | Lack of cohesion in methods                                                        |
| ck\_oo\_fanin                      | Number of other classes that reference the class                                   |
| ck\_oo\_fanout                     | Number of other classes referenced by the class                                    |
| ck\_oo\_noa                        | Number of attributes                                                               |
| ck\_oo\_nopa                       | Number of public attributes                                                        |
| ck\_oo\_nopra                      | Number of private attributes                                                       |
| ck\_oo\_noai                       | Number of attributes inherited                                                     |
| ck\_oo\_loc                        | Number of lines of code                                                            |
| ck\_oo\_nom                        | Number of methods                                                                  |
| ck\_oo\_nopm                       | Number of public methods                                                           |
| ck\_oo\_noprm                      | Number of private methods                                                          |
| ck\_oo\_nomt                       | Number of methods inherited                                                        |
| WCHU\_wmc                          | Weighted churn of weighted method count                                            |
| WCHU\_dit                          | Weighted churn of depth of inheritance tree                                        |
| WCHU\_rfc                          | Weighted churn of response for class                                               |
| WCHU\_noc                          | Weighted churn of number of children                                               |
| WCHU\_cbo                          | Weighted churn of coupling between objects                                         |
| WCHU\_lcom                         | Weighted churn of lack of cohesion in methods                                      |
| WCHU\_fanin                        | Weighted churn of number of other classes that reference the class                 |
| WCHU\_fanout                       | Weighted churn of number of other classes referenced by the class                  |
| WCHU\_noa                          | Weighted churn of number of attributes                                             |
| WCHU\_nopa                         | Weighted churn of number of public attributes                                      |
| WCHU\_nopra                        | Weighted churn of number of private attributes                                     |
| WCHU\_noai                         | Weighted churn of number of attributes inherited                                   |
| WCHU\_loc                          | Weighted churn of number of lines of code                                          |
| WCHU\_nom                          | Weighted churn of number of methods                                                |
| WCHU\_nopm                         | Weighted churn of number of public methods                                         |
| WCHU\_noprm                        | Weighted churn of number of private methods                                        |
| WCHU\_nomt                         | Weighted churn of number of methods inherited                                      |
| LDHH\_wmc                          | Linear decayed history entropy of weighted method count                            |
| LDHH\_dit                          | Linear decayed history entropy of depth of inheritance tree                        |
| LDHH\_rfc                          | Linear decayed history entropy of response for class                               |
| LDHH\_noc                          | Linear decayed history entropy of number of children                               |
| LDHH\_cbo                          | Linear decayed history entropy of coupling between objects                         |
| LDHH\_lcom                         | Linear decayed history entropy of lack of cohesion in methods                      |
| LDHH\_fanin                        | Linear decayed history entropy of number of other classes that reference the class |
| LDHH\_fanout                       | Linear decayed history entropy of number of other classes referenced by the class  |
| LDHH\_noa                          | Linear decayed history entropy of number of attributes                             |
| LDHH\_nopa                         | Linear decayed history entropy of number of public attributes                      |
| LDHH\_nopra                        | Linear decayed history entropy of number of private attributes                     |
| LDHH\_noai                         | Linear decayed history entropy of number of attributes inherited                   |
| LDHH\_loc                          | Linear decayed history entropy of number of lines of code                          |
| LDHH\_nom                          | Linear decayed history entropy of number of methods                                |
| LDHH\_nopm                         | Linear decayed history entropy of number of public methods                         |
| LDHH\_noprm                        | Linear decayed history entropy of number of private methods                        |
| LDHH\_nomt                         | Linear decayed history entropy of number of methods inherited                      |
| CvsEntropy                         | Entropy of CVS change log                                                          |
| CvsWEntropy                        | Weighted Entropy of CVS change log                                                 |
| CvsLogEntropy                      | Logarithmic Entropy of CVS change log                                              |
| CvsExpEntropy                      | Exponential Entropy of CVS change log                                              |
| CvsLinEntropy                      | Linear Entropy of CVS change log                                                   |
| numberOfNonTrivialBugsFoundUntil   | Number of non-trivial bugs found until the corresponding fix                       |
| numberOfCriticalBugsFoundUntil     | Number of critical bugs found until the corresponding fix                          |
| numberOfHighPriorityBugsFoundUntil | Number of high priority bugs found until the corresponding fix                     |
| numberOfMajorBugsFoundUntil        | Number of major bugs found until the corresponding fix                             |
| numberOfBugsFoundUntil             | Number of bugs found until the corresponding fix                                   |

## Metrics Details of JIRA Dataset
| **Abbreviation**          | **Description**                                                            |
| ------------------------- | -------------------------------------------------------------------------- |
| AvgCyclomatic             | Average cyclomatic complexity for all nested functions or methods          |
| SumCyclomatic             | Sum of cyclomatic complexity of all nested functions or methods            |
| AvgCyclomaticModified     | Average modified cyclomatic complexity for all nested functions or methods |
| SumCyclomaticModified     | Sum of modified cyclomatic complexity of all nested functions              |
| AvgCyclomaticStrict       | Average strict cyclomatic complexity for all nested functions or methods   |
| SumCyclomaticStrict       | Sum of strict cyclomatic complexity of all nested functions or methods     |
| AvgEssential              | Average essential complexity for all nested functions or methods           |
| SumEssential              | Sum of essential complexity of all nested functions or methods             |
| AvgLine                   | Average number of lines for all nested functions or methods                |
| AvgLineBlank              | Average number of blank lines for all nested functions or methods          |
| AvgLineCode               | Average number of lines containing source code for all nested functions    |
| AvgLineComment            | Average number of comment lines for all nested functions or methods        |
| CountClassBase            | Number of immediate base classes                                           |
| CountClassCoupled         | Number of other classes coupled to                                         |
| CountClassDerived         | Number of immediate subclasses                                             |
| MaxInheritanceTree        | Maximum depth of class in inheritance tree                                 |
| PercentLackOfCohesion     | 100% minus the average cohesion for package entities                       |
| CountDeclClass            | Number of classes                                                          |
| CountDeclClassMethod      | Number of class methods                                                    |
| CountDeclClassVariable    | Number of class variables                                                  |
| CountDeclFunction         | Number of functions                                                        |
| CountDeclInstanceMethod   | Number of instance methods                                                 |
| CountDeclInstanceVariable | Number of instance variables                                               |
| CountDeclMethod           | Number of local (non-inherited) methods                                    |
| CountDeclMethodDefault    | Number of local default methods                                            |
| CountDeclMethodPrivate    | Number of local (non-inherited) private methods                            |
| CountDeclMethodProtected  | Number of local protected methods                                          |
| CountDeclMethodPublic     | Number of local (non-inherited) public methods                             |
| CountLine                 | Number of physical lines                                                   |
| CountLineBlank            | Number of blank lines                                                      |
| CountLineCode             | Number of lines containing source code                                     |
| CountLineCodeDecl         | Number of lines containing declarative source code                         |
| CountLineCodeExe          | Number of lines containing executable source code                          |
| CountLineComment          | Number of lines containing comment                                         |
| CountSemicolon            | Number of semicolons                                                       |
| CountStmt                 | Number of statements                                                       |
| CountStmtDecl             | Number of declarative statements                                           |
| CountStmtExe              | Number of executable statements                                            |
| MaxCyclomatic             | Maximum cyclomatic complexity of all nested functions or methods           |
| MaxCyclomaticModified     | Maximum modified cyclomatic complexity of nested functions or methods      |
| MaxCyclomaticStrict       | Maximum strict cyclomatic complexity of nested functions or methods        |
| RatioCommentToCode        | Ratio of comment lines to code lines                                       |
| CountInput\_Min           | Min number of calling subprograms plus global variables read               |
| CountInput\_Mean          | Mean number of calling subprograms plus global variables read              |
| CountInput\_Max           | Max number of calling subprograms plus global variables read               |
| CountOutput\_Min          | Min number of called subprograms plus global variables set                 |
| CountOutput\_Mean         | Mean number of called subprograms plus global variables set                |
| CountOutput\_Max          | Max number of called subprograms plus global variables set                 |
| CountPath\_Min            | Min number of unique paths through a body of code                          |
| CountPath\_Mean           | Mean number of unique paths through a body of code                         |
| CountPath\_Max            | Max number of unique paths through a body of code                          |
| MaxNesting\_Min           | Min of maximum nesting level of control constructs in the function         |
| MaxNesting\_Mean          | Mean of maximum nesting level of control constructs in the function        |
| MaxNesting\_Max           | Max of maximum nesting level of control constructs in the function         |
| COMM                      | Number of Git commits                                                      |
| ADDED\_LINES              | Normalized number of lines added to the module                             |
| DEL\_LINES                | Normalized number of lines deleted from the module                         |
| ADEV                      | Number of active developers                                                |
| DDEV                      | Number of distinct developers                                              |
| MINOR\_COMMIT             | Developers contributing <5% of total code changes                          |
| MINOR\_LINE               | Developers contributing <5% of total LOC                                   |
| MAJOR\_COMMIT             | Developers contributing >5% of total code changes                          |
| MAJOR\_LINES              | Developers contributing >5% of total LOC                                   |
| OWN\_COMMIT               | Proportion of code changes by top contributor                              |
| OWN\_LINE                 | Proportion of lines of code by top contributor                             |

## Metrics Details of PROMISE Dataset
| **Abbreviation** | **Description** |
|------------------|-----------------|
| WMC              | Weighted Methods per Class |
| DIT              | Depth of Inheritance Tree |
| NOC              | Number of Children |
| CBO              | Coupling Between Object Classes |
| RFC              | Response for a Class |
| LCOM             | Lack of Cohesion in Methods |
| CA               | Afferent Couplings |
| CE               | Efferent Couplings |
| NPM              | Number of Public Methods |
| LCOM3            | Lack of Cohesion in Methods (variant of LCOM) |
| LOC              | Lines of Code |
| DAM              | Data Access Metric |
| MOA              | Measure of Aggregation |
| MFA              | Measure of Functional Abstraction |
| CAM              | Cohesion Among Methods of a Class |
| IC               | Inheritance Coupling |
| CBM              | Coupling Between Methods |
| AMC              | Average Method Complexity |
| CC               | McCabe’s Cyclomatic Complexity |
| MAX_CC           | Maximum Value of CC Among Methods in the Class |
| AVG_CC           | Average (Arithmetic Mean) CC of Methods in the Class |

## Metrics Details of Kamei Dataset
| **Abbreviation** | **Description** |
|----------|----------------|
| NS     | Number of modified subsystems. |
| ND     | Number of modified directories. |
| NF     | Number of modified files. |
| Entropy | Distribution of modified code across each file, measuring the spread of changes. |
| LA     | Lines of code added during the change. |
| LD     | Lines of code deleted during the change. |
| LT     | Lines of code in a file before the change. |
| FIX    | Binary indicator of whether the change is a defect fix (`1`) or not (`0`). |
| NDEV   | Number of distinct developers who previously modified the affected files. |
| PD     | Average time interval between the current and previous changes to the files. |
| NPT    | Number of unique previous changes to the files. |
| EXP    | Developer’s overall experience, typically measured by number of prior commits. |
| REXP   | Developer’s recent experience, often computed with time-decay weighting. |
| SEXP   | Developer’s experience within the specific subsystem of the modified files. |


## Dataset Summary

| Dataset Family | Projects | No. of Projects | No. of Metrics |
|---|---|---:|---:|
| JIRA | Activemq-5.0.0, Camel-2.10.0, Derby-10.2.1.6, Groovy-1_5_7, Hbase-0.94.0, Hive-0.10.0, Jruby-1.1, Lucene-2.3.0, Wicket-1.3.0.a-1 | 9 | 65 |
| Kamei | Bugzilla, Columba, Postgres | 3 | 14 |
| AEEEM | Equinox, Jdt, Lucene, Mylyn, Pde | 5 | 61 |
| PROMISE | Ant-1.7, Camel-1.6, Jedit-4.3, Prop-2, Velocity-1.6, Xalan-2.7, Xerces-1.4 | 7 | 20 |
| **Total** | — | **24** | — |


### Exact benchmark inventory (manuscript Table II)

| Family | Project/release | Metrics | Instances | Defective (%) |
| --- | --- | --- | --- | --- |
| JIRA | Activemq-5.0.0 | 65 | 1884 | 15.55 |
| JIRA | Camel-2.10.0 | 65 | 7914 | 2.91 |
| JIRA | Derby-10.2.1.6 | 65 | 1963 | 33.67 |
| JIRA | Groovy-1_5_7 | 65 | 757 | 3.43 |
| JIRA | Hbase-0.94.0 | 65 | 1059 | 20.59 |
| JIRA | Hive-0.10.0 | 65 | 1560 | 11.28 |
| JIRA | Jruby-1.1 | 65 | 731 | 11.90 |
| JIRA | Lucene-2.3.0 | 65 | 805 | 24.35 |
| JIRA | Wicket-1.3.0.a-1 | 65 | 1672 | 6.04 |
| Kamei | Bugzilla | 14 | 4620 | 36.71 |
| Kamei | Columba | 14 | 4455 | 30.55 |
| Kamei | Postgres | 14 | 20431 | 25.06 |
| AEEEM | Equinox | 61 | 324 | 39.81 |
| AEEEM | Jdt | 61 | 997 | 20.66 |
| AEEEM | Lucene | 61 | 691 | 9.26 |
| AEEEM | Mylyn | 61 | 1862 | 13.16 |
| AEEEM | Pde | 61 | 1497 | 13.96 |
| PROMISE | Ant-1.7 | 20 | 745 | 22.28 |
| PROMISE | Camel-1.6 | 20 | 965 | 19.48 |
| PROMISE | Jedit-4.3 | 20 | 492 | 2.24 |
| PROMISE | Prop-2 | 20 | 23014 | 10.56 |
| PROMISE | Velocity-1.6 | 20 | 229 | 34.06 |
| PROMISE | Xalan-2.7 | 20 | 909 | 98.80 |
| PROMISE | Xerces-1.4 | 20 | 588 | 74.32 |

### Selection rationale and acquisition

- **JIRA:** all nine distinct projects represented among the 32 original releases; one literature-informed established release per project to reduce cross-version dependence and unequal project representation. Not a random or exhaustive release sample.
- **Kamei:** Bugzilla (4,620), Columba (4,455), and PostgreSQL (20,431) retained for computational feasibility. Eclipse JDT (35,386), Eclipse Platform (64,250), Mozilla (98,275) excluded from the original benchmark because larger source and target tasks increase repeated multi-source computation. This is not evidence for performance on the three excluded projects.
- **AEEEM:** five selected benchmark projects with 61 metrics; all five listed in Table II.
- **PROMISE:** seven literature-informed projects/releases sharing 20 metrics; one release per project, other projects/releases outside the selected scope. Repository: <http://openscience.us/repo> (reference [37], replaces deprecated Google Code URL). Xalan-2.7 and Xerces-1.4 are retained as established high-prevalence releases, not as representative of typical deployment. Xerces-1.4 has 588 instances.

Use the exact project identifiers above, not other versions with similar names. The original benchmark publications are listed above (manuscript references [34]–[37]). The original publications and PROMISE repository link above provide dataset attribution. Place the prepared benchmark files in the four family directories under `Full Dataset-PARTH`; do not include unrelated releases in the primary benchmark. The runner supports CSV, text, ARFF, XLSX and legacy XLS inputs. Its preferred label columns are `RealBug` (JIRA), `bug` (Kamei and PROMISE), and `bugs` (AEEEM, internal family key `aeem`). It maps recognized binary labels and positive numeric defect counts to 1 and non-positive numeric counts to 0, rejects projects with unparseable labels, removes identifiers and obvious leakage fields, and coerces numeric features. JIRA alternative bug-count fields are excluded; the Kamei `FIX` field and AEEEM historical bug-count fields in the original metric dictionaries are subject to the leakage-name filter in this runner. Thus, the dictionaries describe nominal dataset attributes, not a guarantee that every field enters the classifier. The final feature set is logged per task. Dataset inventory includes file SHA-256, label column, instance counts and defect proportions. Exact historical filenames, source download locations and hashes require the prepared benchmark files. The two Lucene targets and two Camel targets belong to different families/releases. The metric dictionaries are retained from the supplied README; verify actual feature columns and label exclusion against the dataset manifest. See the RQ1 subset robustness analysis below for the 21- and 22-target reaggregations.

## RQ1: Comparison with Existing CPDP Methods

The RQ1 folder is the designated location for the nine Python baseline implementations.

| Baseline | Manuscript reference | Implementation source |
| --- | --- | --- |
| CFPS | [11] Sun et al. (2021) | Python reproduction from publication |
| 3SW-MSTL | [13] Bai et al. (2022) | Python reproduction from publication |
| Burak-MHD | [12] Bhat and Farooq (2022) | Python reproduction from publication |
| SSE | [23] Jiang et al. (2024) | Public reference: https://github.com/18ywchen2/SSE |
| MASTER | [8] Tong et al. (2024) | Python reproduction from publication |
| FEDL | [14] Azzeh and Abdel-Rahman (2026) | Python reproduction from publication |
| MCOT-KB | [27] Nikravesh and Keyvanpour (2026) | Python reproduction from publication |
| MJWDEL | [26] Zou et al. (2021) | Python reproduction from publication |
| ManualDown | [18] Zhou (2026) | Public R reference: https://github.com/XiaJiangZKJ/CPDP ; prediction procedure implemented in Python |

SSE supplementary archive: <https://zenodo.org/records/10932549>. The original SSE uses code-level semantic/syntactic information; document exactly how the metric-based evaluation implements or adapts it. ManualDown is an unsupervised comparison and was implemented in Python for consistency with the experimental framework. For the other seven methods, no public author-provided implementation was located during the authors' search; this does not prove none exists.

### Average Performance

| Method | AUC | MCC | G-Mean |
|---|---:|---:|---:|
| **PARTH** | **0.78** | **0.30** | **0.66** |
| CFPS | 0.73 | 0.23 | 0.52 |
| 3SW-MSTL | 0.72 | 0.23 | 0.60 |
| Burak-MHD | 0.74 | 0.25 | 0.63 |
| SSE | 0.73 | 0.21 | 0.49 |
| MASTER | 0.75 | 0.25 | 0.55 |
| FEDL | 0.73 | 0.23 | 0.51 |
| MCOT-KB | 0.71 | 0.24 | 0.61 |
| MJWDEL | 0.71 | 0.20 | 0.60 |
| ManualDown | 0.69 | 0.16 | 0.43 |

The manuscript reports relative improvements of 4.00% in AUC (0.78 versus 0.75) and 20.00% in MCC (0.30 versus 0.25), calculated from displayed means. PARTH also improves G-Mean by 0.03 in absolute terms over the best baseline (0.63). The target tables retain the accepted values; bold entries identify the best displayed value for that target, including ties. Summary means follow the accepted reporting precision, which may differ from directly rounding a mean of already rounded target values.

### Target-Level AUC Results

| Target Project | PARTH | CFPS | 3SW-MSTL | Burak-MHD | SSE | MASTER | FEDL | MCOT-KB | MJWDEL | ManualDown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Activemq-5.0.0 | **0.83** | 0.76 | 0.80 | 0.81 | 0.78 | 0.81 | 0.81 | 0.78 | 0.77 | 0.72 |
| Camel-2.10.0 | **0.82** | 0.75 | 0.74 | 0.80 | 0.81 | 0.80 | 0.78 | 0.77 | 0.76 | 0.65 |
| Derby-10.2.1.6 | **0.85** | 0.80 | 0.78 | 0.79 | 0.77 | 0.78 | 0.78 | 0.70 | 0.70 | 0.70 |
| Groovy-1_5_7 | **0.86** | 0.84 | 0.79 | 0.83 | 0.82 | 0.83 | 0.84 | 0.80 | 0.79 | 0.68 |
| Hbase-0.94.0 | **0.85** | 0.83 | 0.82 | 0.80 | 0.79 | 0.79 | 0.83 | 0.69 | 0.71 | 0.74 |
| Hive-0.10.0 | **0.86** | 0.82 | 0.78 | 0.83 | 0.84 | 0.82 | 0.82 | 0.78 | 0.77 | 0.63 |
| Jruby-1.1 | **0.91** | 0.89 | 0.85 | 0.86 | 0.88 | 0.88 | 0.89 | 0.78 | 0.83 | 0.69 |
| Lucene-2.3.0 | **0.85** | 0.80 | 0.73 | 0.78 | 0.71 | 0.70 | 0.83 | 0.65 | 0.72 | 0.71 |
| Wicket-1.3.0.a-1 | 0.83 | 0.76 | **0.88** | **0.88** | 0.86 | 0.85 | 0.76 | 0.81 | 0.79 | 0.66 |
| Bugzilla | **0.77** | 0.75 | 0.56 | 0.63 | 0.66 | 0.63 | 0.73 | 0.60 | 0.70 | 0.73 |
| Columba | **0.75** | 0.73 | 0.63 | 0.68 | 0.68 | 0.71 | 0.72 | 0.67 | 0.66 | 0.67 |
| Postgres | **0.76** | **0.76** | 0.71 | 0.73 | 0.69 | **0.76** | 0.74 | 0.68 | 0.71 | 0.70 |
| Equinox | **0.72** | 0.70 | 0.71 | 0.67 | 0.68 | 0.71 | 0.63 | 0.67 | 0.65 | 0.64 |
| Jdt | **0.76** | 0.75 | 0.69 | 0.74 | 0.68 | 0.75 | 0.71 | 0.72 | 0.69 | 0.75 |
| Lucene | 0.74 | 0.72 | 0.68 | **0.80** | 0.74 | 0.72 | 0.74 | 0.75 | 0.64 | 0.68 |
| Mylyn | **0.70** | 0.59 | 0.63 | 0.65 | 0.62 | 0.68 | 0.63 | 0.60 | 0.68 | 0.69 |
| Pde | **0.73** | 0.67 | 0.72 | 0.71 | 0.70 | 0.70 | 0.68 | 0.66 | 0.60 | 0.62 |
| Ant-1.7 | 0.74 | 0.70 | 0.70 | 0.72 | **0.80** | **0.80** | 0.66 | 0.73 | 0.76 | 0.72 |
| Camel-1.6 | **0.70** | 0.67 | 0.68 | 0.66 | 0.65 | 0.68 | 0.65 | 0.68 | 0.63 | 0.65 |
| Jedit-4.3 | 0.72 | 0.59 | 0.64 | 0.79 | 0.80 | **0.87** | 0.69 | 0.71 | 0.81 | 0.71 |
| Prop-2 | **0.71** | 0.64 | 0.66 | 0.66 | 0.63 | 0.66 | 0.65 | 0.68 | 0.62 | 0.67 |
| Velocity-1.6 | **0.75** | 0.68 | 0.72 | 0.67 | 0.70 | 0.73 | 0.70 | 0.69 | 0.71 | 0.69 |
| Xalan-2.7 | 0.72 | 0.68 | 0.70 | 0.64 | 0.62 | **0.74** | 0.62 | 0.67 | 0.73 | 0.70 |
| Xerces-1.4 | **0.69** | 0.59 | 0.62 | 0.67 | 0.63 | 0.60 | 0.65 | 0.67 | 0.59 | 0.68 |
| **Average** | **0.78** | 0.73 | 0.72 | 0.74 | 0.73 | 0.75 | 0.73 | 0.71 | 0.71 | 0.69 |

### Target-Level MCC Results

| Target Project | PARTH | CFPS | 3SW-MSTL | Burak-MHD | SSE | MASTER | FEDL | MCOT-KB | MJWDEL | ManualDown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Activemq-5.0.0 | **0.38** | 0.24 | 0.34 | 0.30 | 0.28 | 0.36 | 0.28 | 0.33 | 0.29 | 0.27 |
| Camel-2.10.0 | **0.26** | 0.19 | 0.21 | 0.25 | 0.17 | 0.23 | 0.18 | 0.22 | 0.12 | 0.10 |
| Derby-10.2.1.6 | **0.52** | 0.38 | 0.41 | 0.42 | 0.27 | 0.37 | 0.32 | 0.37 | 0.33 | 0.19 |
| Groovy-1_5_7 | 0.34 | 0.40 | 0.30 | 0.24 | **0.53** | 0.37 | 0.43 | 0.21 | 0.14 | 0.12 |
| Hbase-0.94.0 | **0.42** | 0.40 | 0.36 | 0.35 | 0.32 | 0.34 | 0.40 | 0.28 | 0.29 | 0.24 |
| Hive-0.10.0 | **0.43** | 0.40 | 0.36 | 0.41 | 0.20 | 0.36 | 0.35 | 0.36 | 0.27 | 0.16 |
| Jruby-1.1 | 0.43 | **0.49** | 0.39 | 0.36 | 0.36 | 0.44 | **0.49** | 0.32 | 0.30 | 0.18 |
| Lucene-2.3.0 | **0.48** | 0.32 | 0.33 | 0.32 | 0.24 | 0.26 | 0.30 | 0.22 | 0.25 | 0.14 |
| Wicket-1.3.0.a-1 | 0.17 | 0.15 | 0.14 | **0.32** | 0.31 | 0.29 | 0.23 | 0.31 | 0.24 | 0.21 |
| Bugzilla | **0.38** | 0.21 | 0.07 | 0.24 | 0.19 | 0.06 | 0.14 | 0.22 | 0.35 | 0.17 |
| Columba | **0.32** | 0.30 | 0.23 | 0.29 | 0.18 | 0.26 | 0.27 | 0.28 | 0.25 | 0.11 |
| Postgres | **0.34** | 0.27 | 0.24 | 0.32 | 0.24 | 0.32 | 0.32 | 0.28 | 0.30 | 0.20 |
| Equinox | 0.25 | 0.12 | 0.34 | 0.26 | 0.17 | 0.18 | 0.11 | **0.37** | 0.19 | 0.13 |
| Jdt | **0.27** | 0.24 | 0.20 | 0.22 | 0.11 | 0.26 | 0.18 | 0.25 | 0.13 | 0.25 |
| Lucene | 0.26 | 0.28 | 0.18 | 0.32 | 0.20 | **0.40** | 0.30 | 0.33 | 0.15 | 0.05 |
| Mylyn | **0.23** | 0.16 | 0.16 | 0.21 | 0.12 | 0.17 | 0.15 | 0.17 | 0.20 | 0.20 |
| Pde | **0.24** | 0.21 | 0.22 | 0.22 | 0.19 | 0.22 | 0.16 | 0.23 | 0.14 | 0.13 |
| Ant-1.7 | 0.25 | 0.25 | 0.12 | 0.32 | 0.26 | 0.38 | 0.22 | **0.39** | 0.19 | 0.22 |
| Camel-1.6 | **0.16** | 0.06 | 0.14 | 0.11 | 0.08 | 0.15 | 0.13 | 0.09 | 0.13 | 0.04 |
| Jedit-4.3 | 0.13 | 0.06 | 0.07 | 0.12 | 0.16 | **0.19** | 0.12 | 0.11 | 0.08 | 0.17 |
| Prop-2 | **0.20** | 0.14 | 0.16 | 0.17 | 0.14 | 0.16 | 0.13 | 0.17 | 0.09 | 0.17 |
| Velocity-1.6 | **0.31** | 0.24 | 0.29 | 0.09 | 0.21 | 0.14 | 0.11 | 0.08 | 0.22 | 0.12 |
| Xalan-2.7 | **0.17** | 0.10 | 0.14 | 0.06 | 0.08 | 0.04 | 0.07 | 0.09 | 0.07 | 0.14 |
| Xerces-1.4 | **0.15** | -0.06 | 0.11 | 0.14 | 0.11 | 0.14 | 0.07 | 0.14 | 0.10 | 0.10 |
| **Average** | **0.30** | 0.23 | 0.23 | 0.25 | 0.21 | 0.25 | 0.23 | 0.24 | 0.20 | 0.16 |

### Target-Level G-Mean Results

| Target Project | PARTH | CFPS | 3SW-MSTL | Burak-MHD | SSE | MASTER | FEDL | MCOT-KB | MJWDEL | ManualDown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Activemq-5.0.0 | **0.76** | 0.43 | 0.75 | 0.75 | 0.58 | 0.53 | 0.36 | 0.70 | 0.67 | 0.48 |
| Camel-2.10.0 | 0.68 | 0.48 | 0.62 | 0.65 | 0.26 | 0.51 | 0.46 | **0.74** | 0.58 | 0.36 |
| Derby-10.2.1.6 | **0.78** | 0.50 | 0.68 | 0.72 | 0.40 | 0.61 | 0.44 | 0.59 | 0.65 | 0.52 |
| Groovy-1_5_7 | **0.81** | 0.74 | 0.75 | 0.77 | 0.63 | 0.80 | 0.72 | 0.65 | 0.66 | 0.41 |
| Hbase-0.94.0 | 0.75 | **0.78** | 0.73 | 0.72 | 0.47 | 0.69 | 0.69 | 0.59 | 0.64 | 0.29 |
| Hive-0.10.0 | **0.75** | 0.59 | 0.69 | 0.73 | 0.49 | 0.66 | 0.52 | 0.69 | 0.67 | 0.45 |
| Jruby-1.1 | **0.82** | 0.81 | 0.77 | 0.76 | 0.48 | 0.80 | 0.79 | 0.63 | 0.69 | 0.56 |
| Lucene-2.3.0 | **0.68** | 0.40 | 0.64 | 0.65 | 0.46 | 0.45 | 0.39 | 0.51 | 0.62 | 0.38 |
| Wicket-1.3.0.a-1 | 0.57 | 0.70 | 0.52 | **0.80** | 0.52 | 0.54 | 0.66 | 0.70 | 0.71 | 0.43 |
| Bugzilla | **0.64** | 0.40 | 0.53 | 0.56 | 0.52 | 0.50 | 0.55 | 0.55 | 0.58 | 0.31 |
| Columba | **0.65** | 0.61 | 0.58 | 0.63 | 0.46 | 0.52 | 0.57 | 0.59 | 0.61 | 0.50 |
| Postgres | **0.68** | 0.50 | 0.63 | 0.61 | 0.54 | 0.53 | 0.65 | 0.66 | 0.65 | 0.40 |
| Equinox | **0.61** | 0.30 | 0.56 | 0.57 | 0.48 | 0.39 | 0.40 | 0.57 | 0.57 | 0.55 |
| Jdt | 0.64 | 0.70 | 0.64 | 0.59 | 0.44 | **0.71** | 0.56 | 0.68 | 0.65 | 0.34 |
| Lucene | 0.66 | 0.34 | 0.44 | 0.70 | 0.52 | 0.54 | 0.31 | **0.72** | 0.60 | 0.46 |
| Mylyn | **0.63** | 0.32 | 0.58 | 0.52 | 0.39 | 0.32 | 0.47 | 0.57 | 0.60 | 0.42 |
| Pde | **0.67** | 0.43 | 0.65 | 0.62 | 0.50 | 0.49 | 0.49 | 0.63 | 0.58 | 0.27 |
| Ant-1.7 | 0.64 | 0.64 | 0.29 | **0.68** | 0.61 | 0.62 | 0.61 | 0.67 | 0.59 | 0.49 |
| Camel-1.6 | **0.57** | 0.49 | 0.52 | 0.55 | 0.43 | 0.49 | 0.55 | 0.56 | 0.50 | 0.37 |
| Jedit-4.3 | 0.53 | 0.50 | 0.62 | 0.60 | 0.57 | **0.82** | 0.63 | 0.60 | 0.54 | 0.44 |
| Prop-2 | **0.60** | 0.57 | 0.58 | 0.54 | 0.52 | 0.55 | 0.38 | 0.58 | 0.53 | 0.58 |
| Velocity-1.6 | **0.64** | 0.52 | 0.62 | 0.53 | 0.55 | 0.51 | 0.54 | 0.56 | 0.58 | 0.33 |
| Xalan-2.7 | **0.61** | 0.35 | 0.60 | 0.47 | 0.49 | 0.36 | 0.38 | 0.48 | 0.53 | 0.39 |
| Xerces-1.4 | 0.48 | 0.41 | 0.52 | 0.46 | **0.56** | 0.33 | 0.15 | 0.54 | 0.44 | 0.50 |
| **Average** | **0.66** | 0.52 | 0.60 | 0.63 | 0.49 | 0.55 | 0.51 | 0.61 | 0.60 | 0.43 |


### Comparative statistical analysis (Table IV)

Each target is a paired unit; each method score is its mean over 30 repetitions. Apply Friedman across ten methods, followed by two-sided Wilcoxon signed-rank tests comparing PARTH with each baseline and Benjamini–Hochberg adjustment within each metric (α = 0.05). Average ranks use descending performance and average ranks for ties. Vargha–Delaney A12 is the probability of superiority across all cross-sample score pairs, with half-credit for equality; it is not intrinsically paired. Classify magnitudes using final two-decimal A12 values: N below 0.56, S 0.56–<0.64, M 0.64–<0.71, L ≥0.71. For paired effects use signed-rank biserial correlation: (sum positive ranks − sum negative ranks)/(sum positive + sum negative), excluding zero differences, average ranks for tied absolute differences; positive favors PARTH. Compute paired differences as PARTH minus comparator.

#### Manuscript-reported Friedman tests

| Metric | χ² | p-value |
|---|---:|---:|
| AUC | 65.82 | 1.00e-10 |
| MCC | 63.53 | 2.78e-10 |
| G-Mean | 92.99 | 4.09e-16 |

#### Manuscript-reported pairwise comparisons (A12–magnitude; BH-adjusted p)

| Comparator | AUC | MCC | G-Mean |
| --- | --- | --- | --- |
| CFPS | 0.67-M; 5.89e-5 | 0.64-M; 8.10e-4 | 0.78-L; 7.05e-4 |
| 3SW-MSTL | 0.73-L; 1.19e-4 | 0.67-M; 5.43e-4 | 0.66-M; 8.77e-4 |
| Burak-MHD | 0.64-M; 7.08e-3 | 0.60-S; 7.14e-3 | 0.59-S; 1.34e-2 |
| SSE | 0.68-M; 2.71e-3 | 0.72-L; 2.63e-3 | 0.94-L; 1.97e-4 |
| MASTER | 0.60-S; 1.42e-2 | 0.59-S; 4.10e-2 | 0.75-L; 8.77e-4 |
| FEDL | 0.68-M; 5.89e-5 | 0.67-M; 2.63e-3 | 0.81-L; 6.82e-4 |
| MCOT-KB | 0.79-L; 5.89e-5 | 0.63-S; 1.99e-2 | 0.66-M; 2.66e-2 |
| MJWDEL | 0.75-L; 3.79e-4 | 0.74-L; 4.04e-4 | 0.69-M; 7.05e-4 |
| ManualDown | 0.91-L; 5.89e-5 | 0.86-L; 4.04e-4 | 0.98-L; 1.97e-4 |

#### Recomputed ranks and win/tie/loss (PARTH versus baseline)

| Method | AUC rank | MCC rank | G-Mean rank | AUC W/T/L | MCC W/T/L | G-Mean W/T/L |
| --- | --- | --- | --- | --- | --- | --- |
| PARTH | 1.71 | 2.23 | 2.12 | — | — | — |
| CFPS | 5.65 | 5.75 | 6.77 | 23/1/0 | 20/1/3 | 20/1/3 |
| 3SW-MSTL | 6.12 | 5.60 | 4.38 | 23/0/1 | 23/0/1 | 21/1/2 |
| Burak-MHD | 4.79 | 4.15 | 3.85 | 21/0/3 | 20/0/4 | 20/0/4 |
| SSE | 5.81 | 6.75 | 7.42 | 20/1/3 | 20/0/4 | 22/0/2 |
| MASTER | 4.17 | 4.40 | 6.29 | 19/1/4 | 18/0/6 | 22/0/2 |
| FEDL | 5.54 | 6.35 | 6.88 | 23/1/0 | 20/0/4 | 22/0/2 |
| MCOT-KB | 6.81 | 4.96 | 3.96 | 23/0/1 | 20/0/4 | 17/0/7 |
| MJWDEL | 7.19 | 7.00 | 4.79 | 21/0/3 | 23/0/1 | 21/0/3 |
| ManualDown | 7.21 | 7.81 | 8.54 | 24/0/0 | 22/0/2 | 23/0/1 |

#### Recomputed paired differences and matched-pairs rank-biserial effects

Mean/median differences are absolute score differences; rank-biserial correlation is unitless. Values below are computed from the RQ1 tables above.

| Comparator | Metric | Mean Δ | Median Δ | Rank-biserial | Nonzero pairs |
| --- | --- | --- | --- | --- | --- |
| CFPS | AUC | 0.05 | 0.04 | 1.00 | 23 |
| CFPS | MCC | 0.06 | 0.07 | 0.85 | 23 |
| CFPS | G-Mean | 0.14 | 0.14 | 0.86 | 23 |
| 3SW-MSTL | AUC | 0.06 | 0.06 | 0.93 | 24 |
| 3SW-MSTL | MCC | 0.07 | 0.06 | 0.88 | 24 |
| 3SW-MSTL | G-Mean | 0.06 | 0.05 | 0.81 | 23 |
| Burak-MHD | AUC | 0.03 | 0.04 | 0.66 | 24 |
| Burak-MHD | MCC | 0.04 | 0.03 | 0.65 | 24 |
| Burak-MHD | G-Mean | 0.03 | 0.04 | 0.58 | 24 |
| SSE | AUC | 0.05 | 0.05 | 0.75 | 23 |
| SSE | MCC | 0.08 | 0.09 | 0.73 | 24 |
| SSE | G-Mean | 0.17 | 0.16 | 0.96 | 24 |
| MASTER | AUC | 0.03 | 0.02 | 0.62 | 23 |
| MASTER | MCC | 0.04 | 0.03 | 0.48 | 24 |
| MASTER | G-Mean | 0.11 | 0.13 | 0.80 | 24 |
| FEDL | AUC | 0.05 | 0.04 | 1.00 | 23 |
| FEDL | MCC | 0.07 | 0.08 | 0.74 | 24 |
| FEDL | G-Mean | 0.15 | 0.13 | 0.86 | 24 |
| MCOT-KB | AUC | 0.07 | 0.06 | 0.99 | 24 |
| MCOT-KB | MCC | 0.05 | 0.06 | 0.56 | 24 |
| MCOT-KB | G-Mean | 0.05 | 0.05 | 0.49 | 24 |
| MJWDEL | AUC | 0.07 | 0.07 | 0.87 | 24 |
| MJWDEL | MCC | 0.09 | 0.10 | 0.94 | 24 |
| MJWDEL | G-Mean | 0.06 | 0.06 | 0.83 | 24 |
| ManualDown | AUC | 0.09 | 0.07 | 1.00 | 24 |
| ManualDown | MCC | 0.14 | 0.13 | 0.91 | 24 |
| ManualDown | G-Mean | 0.23 | 0.26 | 0.99 | 24 |

#### Recomputed statistical checks from the supplied target tables

| Metric | χ² | p-value |
| --- | --- | --- |
| AUC | 65.82 | 1.00e-10 |
| MCC | 63.53 | 2.78e-10 |
| G-Mean | 92.99 | 4.09e-16 |

All three Friedman results, all 27 two-sided Wilcoxon/BH adjusted p-values (asymptotic calculation, no continuity correction, direct input score vectors), and all 27 A12 values reproduce manuscript Table IV at its displayed precision. The rounded A12 magnitudes follow the agreed two-decimal convention. This verifies the statistical calculations on the supplied target means, not the underlying prediction runs.

#### PARTH variability

| Aggregation basis | AUC SD | MCC SD | G-Mean SD | 
| --- | --- | --- | --- | 
| Across 24 target means | 0.06 | 0.11 | 0.09 |
| Across 720 runs | 0.10 | 0.14 | 0.10 | 
| Mean of 24 within-project SDs | 0.02 | 0.03 | 0.03 |

The reported pooled SDs at original supplied precision are 0.1040/0.1415/0.0967; mean within-project SDs are 0.0233/0.0324/0.0290. These are not confidence intervals. The underlying 720 run records and SD convention are required to verify those two rows. Project tasks may share source projects; nominal significance is interpreted cautiously. No run-level SD is claimed for other methods.

#### Dataset-family descriptive robustness (recomputed)

| Family | Targets | Method | AUC | MCC | G-Mean |
| --- | --- | --- | --- | --- | --- |
| JIRA | 9 | PARTH | 0.85 | 0.38 | 0.73 |
| JIRA | 9 | CFPS | 0.81 | 0.33 | 0.60 |
| JIRA | 9 | 3SW-MSTL | 0.80 | 0.32 | 0.68 |
| JIRA | 9 | Burak-MHD | 0.82 | 0.33 | 0.73 |
| JIRA | 9 | SSE | 0.81 | 0.30 | 0.48 |
| JIRA | 9 | MASTER | 0.81 | 0.34 | 0.62 |
| JIRA | 9 | FEDL | 0.82 | 0.33 | 0.56 |
| JIRA | 9 | MCOT-KB | 0.75 | 0.29 | 0.64 |
| JIRA | 9 | MJWDEL | 0.76 | 0.25 | 0.65 |
| JIRA | 9 | ManualDown | 0.69 | 0.18 | 0.43 |
| Kamei | 3 | PARTH | 0.76 | 0.35 | 0.66 |
| Kamei | 3 | CFPS | 0.75 | 0.26 | 0.50 |
| Kamei | 3 | 3SW-MSTL | 0.63 | 0.18 | 0.58 |
| Kamei | 3 | Burak-MHD | 0.68 | 0.28 | 0.60 |
| Kamei | 3 | SSE | 0.68 | 0.20 | 0.51 |
| Kamei | 3 | MASTER | 0.70 | 0.21 | 0.52 |
| Kamei | 3 | FEDL | 0.73 | 0.24 | 0.59 |
| Kamei | 3 | MCOT-KB | 0.65 | 0.26 | 0.60 |
| Kamei | 3 | MJWDEL | 0.69 | 0.30 | 0.61 |
| Kamei | 3 | ManualDown | 0.70 | 0.16 | 0.40 |
| AEEEM | 5 | PARTH | 0.73 | 0.25 | 0.64 |
| AEEEM | 5 | CFPS | 0.69 | 0.20 | 0.42 |
| AEEEM | 5 | 3SW-MSTL | 0.69 | 0.22 | 0.57 |
| AEEEM | 5 | Burak-MHD | 0.71 | 0.25 | 0.60 |
| AEEEM | 5 | SSE | 0.68 | 0.16 | 0.47 |
| AEEEM | 5 | MASTER | 0.71 | 0.25 | 0.49 |
| AEEEM | 5 | FEDL | 0.68 | 0.18 | 0.45 |
| AEEEM | 5 | MCOT-KB | 0.68 | 0.27 | 0.63 |
| AEEEM | 5 | MJWDEL | 0.65 | 0.16 | 0.60 |
| AEEEM | 5 | ManualDown | 0.68 | 0.15 | 0.41 |
| PROMISE | 7 | PARTH | 0.72 | 0.20 | 0.58 |
| PROMISE | 7 | CFPS | 0.65 | 0.11 | 0.50 |
| PROMISE | 7 | 3SW-MSTL | 0.67 | 0.15 | 0.54 |
| PROMISE | 7 | Burak-MHD | 0.69 | 0.14 | 0.55 |
| PROMISE | 7 | SSE | 0.69 | 0.15 | 0.53 |
| PROMISE | 7 | MASTER | 0.73 | 0.17 | 0.53 |
| PROMISE | 7 | FEDL | 0.66 | 0.12 | 0.46 |
| PROMISE | 7 | MCOT-KB | 0.69 | 0.15 | 0.57 |
| PROMISE | 7 | MJWDEL | 0.69 | 0.13 | 0.53 |
| PROMISE | 7 | ManualDown | 0.69 | 0.14 | 0.44 |


#### Dataset-selection and high-prevalence robustness (R3Q3; recomputed)

These are post-hoc reaggregations of existing target results; no source pools are changed and no models are retrained.

| Scope | Method | AUC | MCC | G-Mean |
| --- | --- | --- | --- | --- |
| 21 targets (exclude Kamei) | PARTH | 0.78 | 0.29 | 0.66 |
| 21 targets (exclude Kamei) | CFPS | 0.73 | 0.23 | 0.52 |
| 21 targets (exclude Kamei) | 3SW-MSTL | 0.73 | 0.24 | 0.61 |
| 21 targets (exclude Kamei) | Burak-MHD | 0.75 | 0.25 | 0.64 |
| 21 targets (exclude Kamei) | SSE | 0.74 | 0.21 | 0.49 |
| 21 targets (exclude Kamei) | MASTER | 0.76 | 0.26 | 0.56 |
| 21 targets (exclude Kamei) | FEDL | 0.73 | 0.23 | 0.50 |
| 21 targets (exclude Kamei) | MCOT-KB | 0.71 | 0.24 | 0.62 |
| 21 targets (exclude Kamei) | MJWDEL | 0.71 | 0.19 | 0.60 |
| 21 targets (exclude Kamei) | ManualDown | 0.68 | 0.16 | 0.43 |
| 22 targets (exclude Xalan and Xerces) | PARTH | 0.78 | 0.31 | 0.67 |
| 22 targets (exclude Xalan and Xerces) | CFPS | 0.74 | 0.25 | 0.53 |
| 22 targets (exclude Xalan and Xerces) | 3SW-MSTL | 0.72 | 0.24 | 0.61 |
| 22 targets (exclude Xalan and Xerces) | Burak-MHD | 0.75 | 0.27 | 0.65 |
| 22 targets (exclude Xalan and Xerces) | SSE | 0.74 | 0.22 | 0.49 |
| 22 targets (exclude Xalan and Xerces) | MASTER | 0.76 | 0.27 | 0.57 |
| 22 targets (exclude Xalan and Xerces) | FEDL | 0.74 | 0.24 | 0.53 |
| 22 targets (exclude Xalan and Xerces) | MCOT-KB | 0.71 | 0.25 | 0.62 |
| 22 targets (exclude Xalan and Xerces) | MJWDEL | 0.71 | 0.21 | 0.61 |
| 22 targets (exclude Xalan and Xerces) | ManualDown | 0.69 | 0.16 | 0.42 |

Final response-sheet summaries: 21 targets: PARTH 0.78/0.29/0.66 versus best competing 0.76/0.26/0.64; 22 targets: PARTH 0.78/0.31/0.67 versus best competing 0.76/0.27/0.65. Best competing values may belong to different methods. 

## RQ2: Contribution of PARTH Components

### Evaluation Protocol and Original Classifier

The RQ2 experiments use the same 24 target projects from JIRA, Kamei, AEEEM, and PROMISE under the within-family, leave-one-project-out cross-project defect prediction protocol. The manuscript specifies 30 runs per target, with target defect labels reserved for final evaluation. For the original seven ablations, one component is removed or replaced while the remainder of the PARTH pipeline is retained.

**Gradient Boosting (GB) is the original and default PARTH classifier.** Accordingly, **`PARTH`** always denotes the complete PARTH representation, its project-, class-, and confidence-aware training weights, and the original scikit-learn `GradientBoostingClassifier` (100 estimators; decision threshold 0.5). **`PARTH-RF`** and **`PARTH-LR`** are *additional controlled variants*: they retain the PARTH representation and weighting strategy but replace GB with Random Forest (RF) or Logistic Regression (LR). They are not replacements for the original GB-based PARTH method. The original GB-based PARTH configuration is unchanged throughout the main ablation and weighting analyses.

### Experimental Configurations

**Original component ablations (the seven variants shown in manuscript Figure 2):**

| Variant | Isolated intervention |
|---|---|
| w/o Context | Replace each project's local contexts with a single context. |
| w/o Project Mass | Remove the equal-project contribution mechanism from source-context transport mass allocation. |
| Balanced OT | Require full transport mass, instead of the original partial-transport setting. |
| w/o Reciprocal | Use one-sided source-to-target relation selection rather than reciprocal matching. |
| w/o Alignment | Disable confidence-guided barycentric alignment. |
| w/o Hypergraph | Classify using aligned features without hypergraph propagation. |
| w/o Weighting | Replace the complete project-, class-, and confidence-aware training weights with uniform instance weights. |

**Additional factorial weighting controls:** The eight configurations of a three-factor (`2^3`) design comprise full PARTH (project + class + confidence), uniform weighting, Project Weight Only, Class Weight Only, Confidence Weight Only, Project + Class Weight, Project + Confidence Weight, and Class + Confidence Weight. These variants retain the original GB classifier and the remainder of the PARTH pipeline. Here, *project weighting* refers to the classifier's instance weights and must not be confused with *project-aware transport mass* in the separate `w/o Project Mass` ablation.

**Additional representation controls:** Local-only Hypergraph, Cross-domain-only Hypergraph, k-NN Graph, Centroid Augmentation, and First-order Propagation evaluate simpler ways of using source/target structure or features. First-order propagation changes the propagation depth, rather than replacing the classifier. All five retain the original GB classifier.

**Classifier-controlled comparisons:** Gradient Boosting (GB) remains the original PARTH classifier. To assess whether the contributions of the PARTH representation and source weighting depend on this choice, we additionally compare matched configurations using Random Forest (RF) and Logistic Regression (LR).

| Representation and training-weight control | Random Forest (RF) | Logistic Regression (LR) |
|---|---|---|
| Pooled preprocessed features; uniform weights | `Pooled-RF` | `Pooled-LR` |
| Pooled preprocessed features; project/class-balanced weights | `Project-Class-Balanced-RF` | `Project-Class-Balanced-LR` |
| Complete PARTH representation and source weights | `PARTH-RF` | `PARTH-LR` |

These comparisons evaluate classifier dependence while preserving the complete GB-based PARTH method as the reference. The full-source GB pooling comparisons are reported separately in RQ4 to avoid duplication. All comparisons here are descriptive aggregates.

### Average Performance

| Variant | AUC | MCC | G-Mean |
|---|---:|---:|---:|
| **PARTH** | **0.78** | **0.30** | **0.66** |
| w/o Context | 0.73 | 0.22 | 0.56 |
| w/o Project Mass | 0.74 | 0.26 | 0.62 |
| Balanced OT | 0.74 | 0.26 | 0.62 |
| w/o Reciprocal | 0.74 | 0.24 | 0.60 |
| w/o Alignment | 0.75 | 0.26 | 0.62 |
| w/o Hypergraph | 0.74 | 0.26 | 0.62 |
| w/o Weighting | 0.75 | 0.26 | 0.63 |
| Project Weight Only | 0.75 | 0.27 | 0.64 |
| Class Weight Only | 0.75 | 0.27 | 0.64 |
| Confidence Weight Only | 0.75 | 0.27 | 0.64 |
| Project + Class Weight | 0.77 | 0.28 | 0.65 |
| Project + Confidence Weight | 0.76 | 0.28 | 0.65 |
| Class + Confidence Weight | 0.76 | 0.28 | 0.65 |
| Local-only Hypergraph | 0.76 | 0.27 | 0.63 |
| Cross-domain-only Hypergraph | 0.75 | 0.27 | 0.63 |
| k-NN Graph | 0.75 | 0.27 | 0.63 |
| Centroid Augmentation | 0.75 | 0.26 | 0.63 |
| First-order Propagation | 0.76 | 0.28 | 0.63 |
| PARTH-LR | 0.76 | 0.28 | 0.65 |
| PARTH-RF | 0.77 | 0.29 | **0.66** |
| Pooled-LR | 0.72 | 0.19 | 0.54 |
| Pooled-RF | 0.72 | 0.21 | 0.54 |
| Project-Class-Balanced-LR | 0.74 | 0.23 | 0.58 |
| Project-Class-Balanced-RF | 0.75 | 0.24 | 0.59 |

### Interpretation of the Controlled Experiments

**Original component ablations.** The seven original ablations all have lower mean AUC, MCC, and G-Mean than the complete PARTH framework. Removing local contexts has the largest overall reduction among these seven ablations (approximately 0.048 AUC, 0.076 MCC, and 0.103 G-Mean); removing reciprocal assessment decreases the same measures by approximately 0.039, 0.054, and 0.059. These are absolute differences between aggregate means, not relative percentage changes.

**Granular weighting.** The complete project + class + confidence weighting configuration achieves mean AUC/MCC/G-Mean of approximately **0.776/0.295/0.661**, compared with **0.745/0.259/0.626** under uniform weights. Each weighting factor has a positive average main effect over the factorial configurations. The full combination also has the highest average performance among the eight combinations. These descriptive results support retaining the three mechanisms, without requiring that each factor be advantageous for every individual project or proving positive statistical interactions.

**Relational representation.** The complete PARTH hypergraph achieves approximately **0.776/0.295/0.661**, versus **0.762/0.284/0.634** for first-order propagation, the strongest of the five tested simpler representation controls on the three aggregate measures. Comparisons with local-only and cross-domain-only hypergraphs, a k-NN graph, and centroid augmentation further support combining local and cross-project relationships. The outcome does not imply universal superiority over all graph constructions or at every individual target.

**Classifier controls.** Full PARTH retains the original **Gradient Boosting (GB)** classifier and achieves approximately **0.776/0.295/0.661** for mean AUC/MCC/G-Mean. Under matched RF and LR classifiers, PARTH-based configurations outperform their corresponding pooled and project/class-balanced controls on average. **PARTH-RF** (approximately **0.773/0.292/0.658**) and **PARTH-LR** (approximately **0.765/0.280/0.652**) are supplementary classifier-substitution experiments; they do not change the original GB-based PARTH method. The benefits vary across individual targets.


### Target-Level AUC Results

| Target Project | PARTH | w/o Context | w/o Project Mass | Balanced OT | w/o Reciprocal | w/o Alignment | w/o Hypergraph | w/o Weighting | Project Weight Only | Class Weight Only | Confidence Weight Only | Project + Class Weight | Project + Confidence Weight | Class + Confidence Weight | Local-only Hypergraph | Cross-domain-only Hypergraph | k-NN Graph | Centroid Augmentation | First-order Propagation | PARTH-LR | PARTH-RF | Pooled-LR | Pooled-RF | Project-Class-Balanced-LR | Project-Class-Balanced-RF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Activemq-5.0.0 | **0.83** | 0.76 | 0.77 | 0.77 | 0.78 | 0.76 | 0.77 | 0.79 | 0.80 | 0.80 | 0.81 | 0.81 | 0.82 | 0.82 | 0.79 | 0.78 | 0.81 | 0.76 | 0.76 | 0.81 | 0.82 | 0.73 | 0.76 | 0.73 | 0.78 |
| Camel-2.10.0 | 0.82 | 0.78 | 0.78 | 0.79 | 0.80 | 0.78 | 0.78 | 0.80 | 0.79 | 0.81 | 0.81 | 0.81 | 0.81 | 0.82 | 0.79 | 0.79 | 0.79 | 0.78 | 0.79 | **0.83** | **0.83** | 0.79 | 0.78 | 0.79 | 0.79 |
| Derby-10.2.1.6 | **0.85** | 0.81 | 0.82 | 0.82 | 0.81 | 0.82 | 0.81 | 0.82 | 0.82 | **0.85** | 0.83 | **0.85** | 0.83 | **0.85** | **0.85** | 0.83 | 0.84 | 0.82 | **0.85** | **0.85** | 0.84 | 0.80 | 0.77 | 0.79 | 0.79 |
| Groovy-1_5_7 | 0.86 | 0.86 | 0.86 | 0.86 | 0.85 | 0.84 | 0.85 | 0.85 | 0.85 | 0.86 | 0.87 | 0.86 | 0.87 | 0.87 | 0.84 | 0.87 | 0.85 | 0.86 | **0.89** | 0.86 | 0.86 | 0.86 | 0.88 | 0.85 | 0.84 |
| Hbase-0.94.0 | 0.85 | 0.82 | 0.82 | 0.82 | 0.81 | 0.82 | 0.82 | 0.83 | 0.83 | 0.82 | 0.83 | 0.83 | 0.84 | 0.84 | 0.84 | 0.83 | 0.83 | 0.81 | **0.87** | 0.85 | 0.84 | 0.81 | 0.80 | 0.82 | 0.81 |
| Hive-0.10.0 | **0.86** | 0.82 | 0.83 | 0.83 | 0.82 | 0.82 | 0.83 | 0.83 | 0.84 | 0.84 | 0.83 | 0.85 | 0.85 | 0.84 | 0.84 | **0.86** | 0.84 | 0.83 | 0.84 | 0.85 | 0.85 | 0.81 | 0.81 | 0.83 | 0.84 |
| Jruby-1.1 | 0.91 | 0.88 | 0.87 | 0.87 | 0.88 | 0.87 | 0.87 | 0.87 | 0.88 | 0.88 | 0.88 | 0.89 | 0.90 | 0.89 | 0.88 | **0.92** | 0.88 | 0.88 | 0.89 | 0.89 | 0.90 | 0.89 | 0.91 | 0.90 | 0.90 |
| Lucene-2.3.0 | 0.85 | 0.84 | 0.85 | 0.85 | 0.83 | 0.85 | 0.85 | 0.83 | 0.84 | 0.83 | 0.83 | 0.85 | 0.85 | 0.84 | 0.84 | **0.87** | 0.85 | 0.86 | **0.87** | 0.82 | 0.84 | 0.86 | **0.87** | 0.82 | 0.83 |
| Wicket-1.3.0.a-1 | 0.83 | 0.81 | 0.81 | 0.80 | 0.77 | 0.80 | 0.81 | 0.81 | 0.81 | 0.80 | 0.82 | 0.81 | 0.83 | 0.82 | 0.80 | 0.82 | 0.80 | 0.83 | **0.85** | 0.84 | 0.82 | 0.80 | 0.80 | 0.82 | 0.80 |
| Bugzilla | 0.77 | 0.69 | 0.72 | 0.74 | 0.72 | 0.73 | 0.72 | 0.73 | 0.75 | 0.75 | 0.75 | 0.76 | 0.77 | 0.76 | **0.78** | 0.74 | 0.74 | 0.74 | 0.74 | 0.74 | 0.77 | 0.66 | 0.67 | 0.68 | 0.72 |
| Columba | **0.75** | 0.71 | 0.72 | 0.72 | 0.72 | 0.73 | 0.72 | 0.71 | 0.73 | 0.72 | 0.71 | 0.74 | 0.73 | 0.73 | **0.75** | 0.71 | 0.73 | 0.72 | 0.71 | 0.72 | **0.75** | 0.69 | 0.70 | 0.69 | 0.71 |
| Postgres | **0.76** | 0.67 | 0.72 | 0.72 | 0.70 | 0.74 | 0.72 | 0.72 | 0.73 | 0.74 | 0.73 | 0.75 | 0.74 | 0.74 | **0.76** | 0.73 | 0.74 | 0.72 | 0.74 | 0.75 | **0.76** | 0.66 | 0.68 | 0.71 | 0.72 |
| Equinox | 0.72 | 0.65 | 0.68 | 0.68 | 0.67 | 0.69 | 0.68 | 0.68 | 0.70 | 0.69 | 0.68 | 0.72 | 0.70 | 0.69 | 0.73 | 0.70 | 0.68 | 0.69 | 0.71 | 0.72 | **0.75** | 0.64 | 0.68 | 0.70 | 0.73 |
| Jdt | 0.76 | 0.70 | 0.72 | 0.72 | 0.71 | 0.73 | 0.72 | 0.72 | 0.73 | 0.72 | 0.74 | 0.73 | 0.75 | 0.75 | 0.71 | 0.73 | 0.71 | 0.73 | 0.75 | 0.76 | **0.78** | 0.69 | 0.73 | 0.75 | 0.76 |
| Lucene | **0.74** | 0.68 | 0.70 | 0.70 | 0.69 | 0.72 | 0.70 | 0.70 | 0.70 | 0.69 | 0.70 | 0.71 | 0.71 | 0.71 | 0.71 | 0.71 | 0.70 | 0.73 | 0.71 | **0.74** | **0.74** | 0.70 | 0.68 | 0.72 | 0.71 |
| Mylyn | 0.70 | 0.65 | 0.67 | 0.67 | 0.66 | 0.67 | 0.67 | 0.67 | 0.69 | 0.68 | 0.67 | **0.71** | 0.69 | 0.68 | 0.66 | 0.69 | 0.70 | 0.67 | 0.69 | 0.69 | 0.69 | 0.65 | 0.65 | 0.68 | 0.69 |
| Pde | 0.73 | 0.67 | 0.69 | 0.69 | 0.68 | 0.71 | 0.69 | 0.69 | 0.71 | 0.71 | 0.70 | 0.72 | 0.72 | 0.72 | 0.72 | 0.70 | 0.67 | 0.70 | 0.73 | 0.69 | **0.74** | 0.62 | 0.67 | 0.64 | 0.69 |
| Ant-1.7 | 0.74 | 0.68 | 0.70 | 0.70 | 0.69 | 0.71 | 0.70 | 0.70 | 0.71 | 0.73 | 0.72 | 0.73 | 0.72 | 0.74 | 0.72 | 0.70 | 0.70 | 0.69 | 0.73 | 0.73 | **0.75** | 0.65 | 0.67 | 0.67 | 0.71 |
| Camel-1.6 | 0.70 | 0.65 | 0.67 | 0.67 | 0.67 | 0.67 | 0.67 | 0.67 | 0.69 | 0.68 | 0.68 | 0.69 | 0.69 | 0.69 | **0.71** | 0.68 | 0.69 | 0.68 | **0.71** | 0.67 | 0.69 | 0.60 | 0.64 | 0.65 | 0.67 |
| Jedit-4.3 | **0.72** | 0.67 | 0.69 | 0.69 | 0.68 | 0.69 | 0.69 | 0.69 | 0.70 | 0.71 | 0.69 | **0.72** | 0.70 | 0.71 | 0.69 | 0.70 | 0.70 | 0.71 | 0.68 | 0.70 | 0.71 | 0.63 | 0.64 | 0.67 | 0.67 |
| Prop-2 | **0.71** | 0.66 | 0.68 | 0.68 | 0.67 | 0.68 | 0.68 | 0.68 | 0.70 | 0.69 | 0.70 | 0.70 | **0.71** | **0.71** | 0.68 | 0.67 | 0.69 | 0.68 | 0.69 | **0.71** | 0.70 | 0.66 | 0.67 | 0.69 | 0.68 |
| Velocity-1.6 | **0.75** | 0.69 | 0.71 | 0.71 | 0.70 | 0.72 | 0.71 | 0.71 | 0.74 | 0.73 | 0.72 | **0.75** | 0.74 | 0.73 | 0.74 | 0.73 | 0.71 | 0.71 | 0.73 | 0.71 | 0.73 | 0.64 | 0.67 | 0.67 | 0.69 |
| Xalan-2.7 | 0.72 | 0.68 | 0.69 | 0.69 | 0.69 | 0.69 | 0.69 | 0.69 | 0.71 | 0.70 | 0.70 | 0.71 | 0.71 | 0.70 | 0.71 | 0.71 | 0.70 | **0.73** | 0.69 | **0.73** | 0.71 | 0.69 | 0.69 | 0.72 | 0.70 |
| Xerces-1.4 | **0.69** | 0.64 | 0.66 | 0.66 | 0.65 | 0.66 | 0.66 | 0.66 | 0.66 | 0.67 | 0.66 | 0.67 | 0.67 | 0.68 | **0.69** | 0.64 | **0.69** | 0.65 | 0.66 | 0.68 | 0.68 | 0.59 | 0.57 | 0.65 | 0.64 |
| **Average** | **0.78** | 0.73 | 0.74 | 0.74 | 0.74 | 0.75 | 0.74 | 0.75 | 0.75 | 0.75 | 0.75 | 0.77 | 0.76 | 0.76 | 0.76 | 0.75 | 0.75 | 0.75 | 0.76 | 0.76 | 0.77 | 0.72 | 0.72 | 0.74 | 0.75 |

### Target-Level MCC Results

| Target Project | PARTH | w/o Context | w/o Project Mass | Balanced OT | w/o Reciprocal | w/o Alignment | w/o Hypergraph | w/o Weighting | Project Weight Only | Class Weight Only | Confidence Weight Only | Project + Class Weight | Project + Confidence Weight | Class + Confidence Weight | Local-only Hypergraph | Cross-domain-only Hypergraph | k-NN Graph | Centroid Augmentation | First-order Propagation | PARTH-LR | PARTH-RF | Pooled-LR | Pooled-RF | Project-Class-Balanced-LR | Project-Class-Balanced-RF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Activemq-5.0.0 | 0.38 | 0.30 | 0.32 | 0.32 | 0.33 | 0.31 | 0.32 | 0.36 | 0.35 | 0.36 | 0.38 | 0.36 | 0.38 | 0.38 | 0.31 | 0.28 | 0.37 | 0.30 | 0.31 | 0.36 | **0.39** | 0.24 | 0.28 | 0.28 | 0.35 |
| Camel-2.10.0 | 0.26 | 0.21 | 0.23 | 0.21 | 0.22 | 0.22 | 0.22 | 0.23 | 0.21 | 0.23 | 0.24 | 0.22 | 0.24 | 0.25 | 0.23 | 0.22 | 0.22 | 0.18 | **0.28** | 0.24 | 0.27 | 0.15 | 0.16 | 0.13 | 0.17 |
| Derby-10.2.1.6 | 0.52 | 0.44 | 0.46 | 0.45 | 0.46 | 0.46 | 0.46 | 0.48 | 0.49 | 0.50 | 0.49 | 0.51 | 0.49 | 0.51 | 0.50 | 0.46 | 0.48 | 0.49 | 0.53 | **0.56** | 0.51 | 0.49 | 0.41 | 0.50 | 0.43 |
| Groovy-1_5_7 | 0.34 | 0.31 | 0.30 | 0.31 | 0.27 | 0.30 | 0.31 | 0.29 | 0.30 | 0.30 | 0.32 | 0.31 | 0.33 | 0.33 | 0.29 | 0.34 | 0.31 | 0.34 | **0.37** | 0.34 | 0.35 | 0.29 | 0.31 | 0.29 | 0.28 |
| Hbase-0.94.0 | 0.42 | 0.37 | 0.37 | 0.38 | 0.31 | 0.39 | 0.38 | 0.37 | 0.36 | 0.37 | 0.38 | 0.38 | 0.39 | 0.39 | 0.40 | 0.40 | 0.37 | 0.36 | **0.44** | 0.41 | 0.43 | 0.35 | 0.37 | 0.36 | 0.35 |
| Hive-0.10.0 | 0.43 | 0.39 | 0.39 | 0.38 | 0.38 | 0.39 | 0.39 | 0.39 | 0.40 | 0.40 | 0.39 | 0.42 | 0.41 | 0.40 | 0.41 | 0.43 | **0.45** | 0.38 | 0.43 | 0.37 | **0.45** | 0.37 | **0.45** | 0.38 | 0.43 |
| Jruby-1.1 | 0.43 | 0.36 | 0.36 | 0.36 | 0.35 | 0.38 | 0.35 | 0.37 | 0.38 | 0.38 | 0.37 | 0.40 | 0.39 | 0.39 | 0.36 | 0.41 | 0.40 | 0.38 | 0.41 | 0.43 | **0.44** | 0.33 | 0.35 | 0.42 | 0.42 |
| Lucene-2.3.0 | 0.48 | 0.45 | 0.45 | 0.49 | 0.41 | 0.47 | 0.47 | 0.45 | 0.48 | 0.47 | 0.45 | 0.49 | 0.48 | 0.46 | 0.49 | **0.51** | 0.48 | 0.47 | 0.47 | 0.41 | 0.46 | 0.44 | 0.47 | 0.41 | 0.47 |
| Wicket-1.3.0.a-1 | 0.17 | 0.11 | 0.13 | 0.13 | 0.07 | 0.13 | 0.13 | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 | 0.16 | 0.16 | 0.14 | **0.18** | 0.14 | 0.17 | 0.17 | 0.14 | 0.15 | 0.06 | 0.07 | 0.04 | 0.05 |
| Bugzilla | 0.38 | 0.29 | 0.35 | 0.35 | 0.33 | 0.34 | 0.34 | 0.35 | 0.35 | 0.37 | 0.38 | 0.37 | 0.37 | **0.39** | 0.36 | 0.36 | 0.35 | 0.32 | 0.34 | 0.35 | 0.38 | 0.21 | 0.23 | 0.28 | 0.30 |
| Columba | **0.32** | 0.21 | 0.29 | 0.29 | 0.28 | 0.29 | 0.29 | 0.28 | 0.29 | 0.29 | 0.28 | 0.31 | 0.30 | 0.30 | **0.32** | 0.27 | 0.30 | 0.29 | 0.22 | 0.28 | 0.31 | 0.20 | 0.22 | 0.23 | 0.23 |
| Postgres | 0.34 | 0.22 | 0.30 | 0.30 | 0.28 | 0.35 | 0.31 | 0.30 | 0.30 | 0.33 | 0.30 | 0.33 | 0.30 | 0.33 | 0.32 | 0.33 | 0.30 | **0.37** | 0.35 | 0.33 | 0.33 | 0.18 | 0.23 | 0.28 | 0.28 |
| Equinox | 0.25 | 0.15 | 0.21 | 0.21 | 0.20 | 0.22 | 0.21 | 0.21 | 0.25 | 0.22 | 0.20 | 0.26 | 0.24 | 0.21 | 0.26 | 0.23 | 0.21 | 0.23 | 0.24 | **0.31** | 0.26 | 0.16 | 0.15 | 0.30 | 0.22 |
| Jdt | 0.27 | 0.17 | 0.23 | 0.22 | 0.21 | 0.25 | 0.22 | 0.22 | 0.25 | 0.23 | 0.24 | 0.26 | 0.26 | 0.25 | 0.23 | 0.26 | 0.24 | 0.25 | 0.24 | 0.25 | **0.32** | 0.09 | 0.19 | 0.17 | 0.24 |
| Lucene | 0.26 | 0.16 | 0.22 | 0.22 | 0.21 | 0.24 | 0.22 | 0.22 | 0.23 | 0.21 | 0.25 | 0.23 | 0.26 | 0.25 | 0.24 | 0.23 | 0.21 | 0.21 | 0.21 | **0.27** | 0.23 | 0.17 | 0.11 | 0.20 | 0.18 |
| Mylyn | 0.23 | 0.15 | 0.21 | 0.20 | 0.19 | 0.20 | 0.20 | 0.20 | 0.21 | 0.22 | 0.19 | 0.23 | 0.21 | 0.21 | 0.21 | 0.24 | **0.25** | 0.21 | 0.22 | 0.24 | 0.22 | 0.15 | 0.14 | 0.23 | 0.23 |
| Pde | 0.24 | 0.14 | 0.20 | 0.20 | 0.19 | 0.22 | 0.20 | 0.20 | 0.20 | 0.20 | 0.23 | 0.20 | 0.23 | 0.23 | 0.22 | 0.19 | 0.21 | 0.21 | 0.25 | 0.17 | **0.26** | 0.02 | 0.09 | 0.08 | 0.17 |
| Ant-1.7 | 0.25 | 0.15 | 0.21 | 0.21 | 0.20 | 0.23 | 0.21 | 0.21 | 0.22 | 0.25 | 0.24 | 0.25 | 0.24 | **0.27** | 0.24 | 0.22 | 0.21 | 0.16 | 0.25 | 0.23 | 0.25 | 0.10 | 0.12 | 0.13 | 0.17 |
| Camel-1.6 | 0.16 | 0.09 | 0.14 | 0.14 | 0.13 | 0.13 | 0.14 | 0.14 | 0.14 | 0.17 | 0.14 | 0.16 | 0.14 | 0.17 | **0.18** | 0.12 | 0.13 | 0.16 | 0.17 | 0.16 | **0.18** | 0.10 | 0.14 | 0.15 | 0.16 |
| Jedit-4.3 | **0.13** | 0.06 | 0.11 | 0.11 | 0.10 | 0.10 | 0.11 | 0.10 | 0.12 | 0.12 | 0.12 | **0.13** | **0.13** | **0.13** | **0.13** | 0.10 | 0.12 | 0.08 | 0.12 | 0.10 | 0.09 | -0.01 | -0.01 | 0.05 | 0.01 |
| Prop-2 | 0.20 | 0.13 | 0.18 | 0.18 | 0.17 | 0.17 | 0.18 | 0.17 | 0.17 | 0.18 | 0.20 | 0.18 | 0.20 | **0.21** | 0.18 | 0.14 | 0.15 | 0.15 | 0.18 | 0.19 | 0.17 | 0.15 | 0.14 | 0.14 | 0.14 |
| Velocity-1.6 | 0.31 | 0.22 | 0.26 | 0.26 | 0.25 | 0.29 | 0.26 | 0.26 | 0.30 | 0.27 | 0.26 | 0.31 | 0.30 | 0.27 | 0.28 | 0.32 | 0.27 | 0.29 | **0.34** | 0.24 | 0.27 | 0.15 | 0.20 | 0.19 | 0.21 |
| Xalan-2.7 | 0.17 | 0.11 | 0.15 | 0.15 | 0.14 | 0.14 | 0.15 | 0.15 | 0.16 | 0.16 | 0.17 | 0.17 | **0.18** | 0.17 | 0.15 | 0.16 | 0.13 | 0.16 | 0.17 | 0.17 | 0.17 | 0.16 | 0.16 | 0.17 | 0.17 |
| Xerces-1.4 | 0.15 | 0.07 | 0.13 | 0.13 | 0.11 | 0.12 | 0.12 | 0.12 | 0.11 | 0.11 | 0.15 | 0.10 | 0.15 | 0.15 | 0.12 | 0.08 | 0.13 | 0.12 | 0.10 | **0.16** | 0.13 | 0.08 | 0.04 | 0.12 | 0.11 |
| **Average** | **0.30** | 0.22 | 0.26 | 0.26 | 0.24 | 0.26 | 0.26 | 0.26 | 0.27 | 0.27 | 0.27 | 0.28 | 0.28 | 0.28 | 0.27 | 0.27 | 0.27 | 0.26 | 0.28 | 0.28 | 0.29 | 0.19 | 0.21 | 0.23 | 0.24 |

### Target-Level G-Mean Results

| Target Project | PARTH | w/o Context | w/o Project Mass | Balanced OT | w/o Reciprocal | w/o Alignment | w/o Hypergraph | w/o Weighting | Project Weight Only | Class Weight Only | Confidence Weight Only | Project + Class Weight | Project + Confidence Weight | Class + Confidence Weight | Local-only Hypergraph | Cross-domain-only Hypergraph | k-NN Graph | Centroid Augmentation | First-order Propagation | PARTH-LR | PARTH-RF | Pooled-LR | Pooled-RF | Project-Class-Balanced-LR | Project-Class-Balanced-RF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Activemq-5.0.0 | 0.76 | 0.72 | 0.72 | 0.72 | 0.73 | 0.71 | 0.72 | 0.74 | 0.74 | 0.75 | 0.77 | 0.74 | 0.77 | 0.77 | 0.71 | 0.72 | **0.81** | 0.72 | 0.66 | 0.74 | 0.79 | 0.73 | 0.80 | 0.67 | 0.77 |
| Camel-2.10.0 | 0.68 | 0.62 | 0.61 | 0.61 | 0.60 | 0.64 | 0.61 | 0.62 | 0.64 | 0.66 | 0.62 | 0.68 | 0.64 | 0.66 | 0.57 | 0.64 | 0.60 | 0.61 | 0.62 | **0.71** | 0.70 | 0.64 | 0.63 | 0.60 | 0.60 |
| Derby-10.2.1.6 | 0.78 | 0.70 | 0.72 | 0.72 | 0.73 | 0.72 | 0.72 | 0.74 | 0.71 | 0.77 | 0.75 | 0.75 | 0.73 | 0.79 | 0.77 | 0.73 | 0.74 | 0.76 | **0.81** | **0.81** | 0.74 | 0.69 | 0.56 | 0.73 | 0.66 |
| Groovy-1_5_7 | 0.81 | 0.79 | 0.78 | 0.79 | 0.78 | 0.78 | 0.79 | 0.77 | 0.79 | 0.79 | 0.80 | 0.80 | 0.81 | 0.81 | 0.74 | 0.82 | 0.78 | 0.82 | **0.84** | 0.79 | 0.82 | 0.76 | 0.80 | 0.71 | 0.73 |
| Hbase-0.94.0 | 0.75 | 0.71 | 0.71 | 0.71 | 0.67 | 0.72 | 0.71 | 0.71 | 0.73 | 0.70 | 0.72 | 0.73 | 0.75 | 0.72 | 0.75 | **0.79** | 0.73 | 0.69 | 0.73 | 0.75 | 0.75 | 0.66 | 0.66 | 0.68 | 0.66 |
| Hive-0.10.0 | 0.75 | 0.73 | 0.72 | 0.72 | 0.73 | 0.72 | 0.72 | 0.72 | 0.73 | 0.71 | 0.72 | 0.73 | 0.74 | 0.72 | 0.72 | **0.76** | 0.73 | 0.70 | 0.74 | 0.73 | 0.73 | 0.66 | 0.68 | 0.73 | 0.73 |
| Jruby-1.1 | **0.82** | 0.77 | 0.76 | 0.76 | 0.76 | 0.77 | 0.76 | 0.77 | 0.78 | 0.79 | 0.77 | 0.81 | 0.78 | 0.79 | 0.75 | 0.75 | 0.78 | 0.76 | **0.82** | **0.82** | 0.79 | 0.71 | 0.69 | 0.81 | 0.76 |
| Lucene-2.3.0 | 0.68 | 0.68 | 0.65 | 0.69 | 0.62 | 0.68 | 0.67 | 0.67 | 0.68 | 0.66 | 0.66 | 0.68 | 0.68 | 0.65 | 0.63 | 0.68 | 0.66 | 0.71 | 0.70 | 0.68 | 0.66 | **0.74** | 0.71 | 0.72 | 0.69 |
| Wicket-1.3.0.a-1 | 0.57 | 0.50 | 0.53 | 0.54 | 0.46 | 0.53 | 0.53 | 0.55 | 0.56 | 0.54 | 0.57 | 0.55 | **0.58** | 0.56 | 0.56 | **0.58** | 0.55 | 0.56 | 0.56 | 0.55 | 0.57 | 0.45 | 0.50 | 0.48 | 0.49 |
| Bugzilla | 0.64 | 0.48 | 0.56 | 0.56 | 0.54 | 0.55 | 0.56 | 0.60 | 0.61 | 0.62 | 0.61 | 0.64 | 0.62 | 0.63 | 0.61 | 0.58 | 0.53 | 0.54 | 0.57 | 0.63 | **0.65** | 0.45 | 0.44 | 0.49 | 0.52 |
| Columba | 0.65 | 0.53 | 0.63 | 0.63 | 0.62 | 0.62 | 0.63 | 0.62 | 0.64 | 0.62 | 0.62 | 0.64 | 0.65 | 0.62 | **0.69** | 0.61 | 0.63 | 0.65 | 0.55 | 0.62 | 0.68 | 0.47 | 0.53 | 0.55 | 0.57 |
| Postgres | 0.68 | 0.45 | 0.64 | 0.64 | 0.62 | 0.67 | 0.64 | 0.64 | 0.64 | 0.67 | 0.65 | 0.67 | 0.65 | 0.67 | **0.70** | 0.64 | 0.63 | 0.67 | 0.66 | **0.70** | 0.67 | 0.42 | 0.42 | 0.53 | 0.48 |
| Equinox | 0.61 | 0.46 | 0.55 | 0.54 | 0.53 | 0.55 | 0.54 | 0.57 | 0.60 | 0.57 | 0.57 | 0.60 | 0.61 | 0.57 | 0.62 | 0.60 | 0.58 | 0.52 | 0.57 | **0.63** | 0.61 | 0.46 | 0.45 | 0.55 | 0.51 |
| Jdt | 0.64 | 0.49 | 0.58 | 0.58 | 0.57 | 0.60 | 0.58 | 0.59 | 0.59 | 0.60 | 0.60 | 0.61 | 0.61 | 0.62 | 0.55 | 0.60 | 0.59 | 0.59 | 0.62 | 0.61 | **0.65** | 0.44 | 0.50 | 0.53 | 0.55 |
| Lucene | 0.66 | 0.50 | 0.61 | 0.60 | 0.59 | 0.62 | 0.61 | 0.62 | 0.63 | 0.61 | 0.66 | 0.62 | 0.67 | 0.65 | 0.61 | 0.62 | 0.61 | 0.64 | 0.63 | **0.68** | 0.64 | 0.52 | 0.47 | 0.59 | 0.54 |
| Mylyn | 0.63 | 0.51 | 0.59 | 0.59 | 0.58 | 0.58 | 0.59 | 0.60 | 0.62 | 0.62 | 0.60 | 0.64 | 0.62 | 0.61 | 0.56 | 0.62 | **0.65** | 0.55 | 0.64 | 0.61 | 0.64 | 0.47 | 0.51 | 0.55 | 0.60 |
| Pde | **0.67** | 0.51 | 0.62 | 0.61 | 0.60 | 0.63 | 0.61 | 0.63 | 0.63 | 0.63 | 0.65 | 0.64 | 0.65 | 0.66 | 0.66 | 0.61 | 0.63 | 0.63 | 0.66 | 0.59 | 0.66 | 0.45 | 0.51 | 0.51 | 0.61 |
| Ant-1.7 | 0.64 | 0.48 | 0.58 | 0.58 | 0.57 | 0.59 | 0.58 | 0.60 | 0.61 | 0.62 | 0.61 | 0.63 | 0.62 | 0.63 | 0.61 | 0.60 | 0.58 | 0.57 | 0.63 | 0.64 | **0.65** | 0.50 | 0.48 | 0.54 | 0.56 |
| Camel-1.6 | 0.57 | 0.47 | 0.54 | 0.54 | 0.53 | 0.53 | 0.54 | 0.55 | 0.55 | 0.57 | 0.55 | 0.57 | 0.55 | 0.57 | 0.57 | 0.57 | 0.54 | 0.57 | 0.56 | **0.58** | **0.58** | 0.45 | 0.47 | 0.49 | 0.49 |
| Jedit-4.3 | 0.53 | 0.42 | 0.50 | 0.49 | 0.48 | 0.49 | 0.49 | 0.51 | 0.51 | **0.54** | 0.51 | 0.53 | 0.51 | **0.54** | 0.48 | 0.51 | 0.52 | 0.49 | 0.49 | 0.51 | 0.52 | 0.36 | 0.38 | 0.48 | 0.47 |
| Prop-2 | **0.60** | 0.49 | 0.56 | 0.56 | 0.55 | 0.55 | 0.56 | 0.57 | 0.58 | 0.57 | 0.59 | 0.58 | **0.60** | 0.59 | 0.55 | 0.54 | 0.56 | 0.57 | 0.57 | 0.57 | 0.56 | 0.46 | 0.49 | 0.52 | 0.50 |
| Velocity-1.6 | 0.64 | 0.50 | 0.58 | 0.58 | 0.57 | 0.60 | 0.58 | 0.59 | 0.65 | 0.62 | 0.60 | **0.66** | 0.65 | 0.61 | 0.55 | 0.59 | 0.61 | 0.60 | 0.60 | 0.59 | 0.64 | 0.43 | 0.50 | 0.47 | 0.53 |
| Xalan-2.7 | 0.61 | 0.52 | 0.58 | 0.58 | 0.57 | 0.57 | 0.58 | 0.59 | 0.58 | 0.61 | 0.59 | 0.60 | 0.59 | 0.61 | 0.61 | 0.63 | 0.57 | **0.64** | 0.60 | 0.62 | 0.63 | 0.56 | 0.55 | 0.59 | 0.60 |
| Xerces-1.4 | **0.48** | 0.36 | 0.44 | 0.44 | 0.43 | 0.44 | 0.44 | 0.45 | 0.45 | 0.44 | **0.48** | 0.45 | **0.48** | 0.47 | 0.46 | 0.40 | 0.45 | 0.46 | 0.41 | **0.48** | 0.44 | 0.40 | 0.32 | 0.47 | 0.42 |
| **Average** | **0.66** | 0.56 | 0.62 | 0.62 | 0.60 | 0.62 | 0.62 | 0.63 | 0.64 | 0.64 | 0.64 | 0.65 | 0.65 | 0.65 | 0.63 | 0.63 | 0.63 | 0.63 | 0.63 | 0.65 | **0.66** | 0.54 | 0.54 | 0.58 | 0.59 |



## RQ3: Confidence-Based Source-Context Prioritization

### Research Question and Evaluation Protocol

**RQ3:** Does PARTH effectively identify and prioritize the source contexts that are most useful for cross-project transfer?

RQ3 examines whether the label-free source-context confidence learned by PARTH is useful for selecting source knowledge under restricted context-retention budgets. The evaluation covers **24 target projects** from **JIRA (9), Kamei (3), AEEEM (5), and PROMISE (7)**, using leave-one-project-out evaluation **within each dataset family**. For every target, the remaining projects in the same family form the labeled source pool. The prescribed evaluation protocol uses **30 independent repetitions per target** and a fixed classification threshold of **0.5** for MCC and G-Mean. All reported predictive metrics are AUC, MCC, and G-Mean; target labels are withheld from model construction and are used only for evaluation and explicitly identified post-hoc analyses.

**Gradient Boosting (GB) remains PARTH's original classifier.** RQ3 does not substitute the classifier, change the proposed transport or hypergraph equations, tune parameters using target labels, or alter the source-project selection protocol. Context-retention experiments compare different rankings of the **same source contexts**. The transport calculation is performed before context restriction; the selected source-context instances and their induced relations are then retained for the downstream representation/prediction procedure. The complete source-context pool at **100% retention** gives the original PARTH configuration.

The reported RQ3 experiment design comprises **33 named configurations**: full PARTH; seven ranking methods at four retention budgets (28 configurations); three alternative relation-matching rules; and one low-confidence retention control. This implies **33 × 24 × 30 = 23,760 planned configuration–target–repetition records**.
### Confidence and Matching Definitions

Let $\Pi_{ij}$ denote the partial-transport mass assigned from source context $i$ to target context $j$, and let $a_i$ and $b_j$ denote their respective available masses. The original two-sided reciprocal support is

$$
R_{ij}=\sqrt{\frac{\Pi_{ij}}{a_i+\delta}\,\frac{\Pi_{ij}}{b_j+\delta}},
\qquad Q_{ij}=\Pi_{ij}R_{ij}.
$$

The PARTH confidence assigned to source context $i$ is

$$
c_i=\frac{\sum_{j\in\mathcal N_i}Q_{ij}}{a_i+\delta},
$$

where $\mathcal N_i$ contains its retained reciprocal matches. As in the manuscript, reciprocal relation selection uses mutual top-$L$ matching with $L=2$ and a support threshold $\rho=0.1$; the original partial-transport mass setting is $m_{\mathrm{OT}}=0.8$. These quantities are obtained without target defect labels.

#### Ranking methods

| Ranking method | Ranking signal / controlled comparison |
|---|---|
| **PARTH confidence** | Descending $c_i$ (the proposed mass-weighted reciprocal confidence over retained matches) |
| Centroid distance | Ascending minimum squared source–target context-centroid distance |
| Random ranking | Reproducible seed-dependent random source-context ordering |
| Raw transport mass | Descending total outgoing transport mass $\sum_j\Pi_{ij}$ |
| Normalized transport mass | Descending $\sum_j\Pi_{ij}/(a_i+\delta)$ |
| One-sided support ranking | Descending $\max_j[\Pi_{ij}/(a_i+\delta)]$ |
| Arithmetic-support ranking | Confidence-like aggregation using the arithmetic mean of the two marginal-normalized supports instead of their geometric mean |

The ranking study retains the **top 25%, 50%, 75%, or 100% of source contexts** under each ordering. These percentages refer to the number of source *contexts*, not the number of source instances or source projects. The seven 100%-retention rows in the ranking table below are a convergence control: with 100% retention, there is no ranking-dependent selection.

#### Alternative relation-matching methods


| Matching configuration | Controlled intervention |
|---|---|
| **PARTH reciprocal matching** | Original geometric two-sided support with mutual top-$L$ selection and threshold $\rho$ |
| One-sided matching | Select source-to-target relations using outgoing normalized support without requiring a reciprocal top-$L$ match |
| Mutual distance matching | Use mutual nearest-centroid matching, retaining the original reciprocal support threshold and support-based edge weights |
| Arithmetic-support matching | Replace the geometric two-sided support with arithmetic two-sided support for matching and corresponding weights |

### A. Context-Retention and Alternative-Ranking Results

The first three ranking methods (PARTH confidence, centroid distance, and random) are shown in **manuscript Figure 3** and summarized at 50% retention in **manuscript Table V**. The additional four rankings are replication-package comparisons. 

| Retention | Ranking method | AUC | MCC | G-Mean |
|---|---|---:|---:|---:|
| 25% | **PARTH confidence** | **0.720** | **0.240** | **0.600** |
| 25% | Raw transport mass | 0.685 | 0.213 | 0.587 |
| 25% | Normalized transport mass | 0.688 | 0.212 | 0.580 |
| 25% | One-sided support | 0.709 | 0.233 | 0.591 |
| 25% | Arithmetic support | **0.720** | **0.240** | **0.600** |
| 25% | Centroid distance | 0.690 | 0.200 | 0.560 |
| 25% | Random ranking | 0.660 | 0.170 | 0.540 |
| 50% | PARTH confidence | 0.760 | 0.280 | 0.640 |
| 50% | Raw transport mass | 0.751 | 0.278 | 0.653 |
| 50% | Normalized transport mass | 0.757 | 0.288 | 0.653 |
| 50% | **One-sided support** | **0.762** | **0.291** | **0.655** |
| 50% | Arithmetic support | 0.760 | 0.280 | 0.640 |
| 50% | Centroid distance | 0.730 | 0.250 | 0.610 |
| 50% | Random ranking | 0.700 | 0.220 | 0.580 |
| 75% | PARTH confidence | 0.770 | 0.290 | 0.660 |
| 75% | Raw transport mass | 0.769 | 0.290 | 0.678 |
| 75% | **Normalized transport mass** | **0.772** | **0.292** | **0.680** |
| 75% | One-sided support | 0.771 | **0.292** | **0.680** |
| 75% | Arithmetic support | 0.770 | 0.290 | 0.660 |
| 75% | Centroid distance | 0.760 | 0.280 | 0.650 |
| 75% | Random ranking | 0.750 | 0.270 | 0.630 |
| 100% | PARTH confidence | 0.780 | 0.300 | 0.660 |
| 100% | Raw transport mass | 0.780 | 0.300 | 0.660 |
| 100% | Normalized transport mass | 0.780 | 0.300 | 0.660 |
| 100% | One-sided support | 0.780 | 0.300 | 0.660 |
| 100% | Arithmetic support | 0.780 | 0.300 | 0.660 |
| 100% | Centroid distance | 0.780 | 0.300 | 0.660 |
| 100% | Random ranking | 0.780 | 0.300 | 0.660 |

At 25%, 50%, and 75% retention, PARTH confidence outperforms the *original* centroid-distance and random ranking baselines on all three aggregate metrics. The differences narrow as the retention budget grows. All seven methods converge to the full-PARTH result of approximately **0.78 AUC, 0.30 MCC, and 0.66 G-Mean** .

**Half-context retention.** Using only the top-confidence 50% of source contexts obtains **0.76 AUC / 0.28 MCC / 0.64 G-Mean**. Relative to full PARTH, this corresponds to **97.44% AUC, 93.33% MCC, and 96.97% G-Mean retention**, calculated from the two-decimal manuscript values (0.76/0.78, 0.28/0.30, and 0.64/0.66). These are descriptive performance ratios, not percentages of instances or contexts selected.

**Interpretation of the additional rankings.** At 25% retention, PARTH confidence ties arithmetic-support ranking to three decimal places and exceeds raw mass, normalized mass, and one-sided support on the reported averages. At 50%, one-sided support is strongest across the three reported metrics. At 75%, normalized mass and one-sided support are competitive or stronger on some metrics; in particular, both report G-Mean 0.680, which exceeds the reported full-PARTH G-Mean 0.660. Such improvements under partial retention are possible if retained source contexts are more useful than the omitted contexts. The results therefore support the usefulness of PARTH confidence **relative to the original distance/random baselines**, but **not universal superiority over all alternative confidence measures**. The identical displayed PARTH/arithmetic scores do not by themselves establish that both methods selected the same context IDs.

### B. Alternative Relation-Matching Results

The following values are from the reported RQ3 matching summary. These configurations use the original GB classifier and full source-context availability, changing the source–target matching rule as defined above.

| Relation-matching rule | AUC | MCC | G-Mean |
|---|---:|---:|---:|
| **PARTH reciprocal matching** | **0.7758** | **0.2954** | **0.6604** |
| One-sided matching | 0.7364 | 0.2410 | 0.6012 |
| Mutual distance matching | 0.7474 | 0.2689 | 0.6308 |
| Arithmetic support matching | 0.7509 | 0.2724 | 0.6222 |

The original reciprocal matching achieves the highest reported mean AUC, MCC, and G-Mean among these four matching configurations. The one-sided matching configuration corresponds conceptually to RQ2's **`w/o Reciprocal`** ablation and is consistent with its approximate three-decimal averages. These controls test the *relation-construction rule*, distinct from the ranking experiments in Section A.

### C. Highest- Versus Lowest-Confidence Retention

The following sanity-check experiment retains half of the source contexts using either the highest or the lowest original PARTH confidence scores, with the original downstream pipeline.

| Retention strategy (50%) | AUC | MCC | G-Mean |
|---|---:|---:|---:|
| Highest-confidence contexts | 0.7600 | 0.2800 | 0.6400 |
| Lowest-confidence contexts | 0.7574 | 0.2789 | 0.6083 |
| **High minus low** | **+0.0026** | **+0.0011** | **+0.0317** |

The highest-confidence half gives better aggregate results on all three metrics, particularly **G-Mean**. The differences for AUC and MCC are small. These are descriptive aggregate differences; the supplied summaries do not establish statistical significance for this particular contrast.

### D. Post-Hoc Defect-Prevalence Compatibility Analysis

This supplementary diagnostic addresses whether transport-derived support is associated with the similarity of observed defect patterns across source and target contexts. It is **post-hoc**: target labels are used only after prediction, never to form the transport plan, define reciprocal matches, calculate ranking scores, select source contexts, or train the classifier.

For a source context $C_i^s$ and target context $C_j^t$, the absolute difference in their observed defective-instance proportions is

$$
\Delta_{ij}=\left|P_s(Y=1\mid C_i^s)-P_t(Y=1\mid C_j^t)\right|.
$$

A **negative Spearman correlation** between a support measure and $\Delta_{ij}$ means that stronger support tends to accompany *smaller* defect-prevalence discrepancies. The reported correlations summarize target-level analyses, rather than treating all context pairs and repeated runs as independent projects.

#### D.1 Support measures versus prevalence discrepancy

| Pair-level support measure | Mean Spearman $\rho$ | Across-target SD |
|---|---:|---:|
| **Reciprocal support** $R_{ij}$ | **-0.216121** | 0.190734 |
| Raw pairwise transport mass $\Pi_{ij}$ | -0.215108 | 0.189684 |
| Source-to-target normalized support | -0.211845 | 0.190155 |
| Target-to-source normalized support | -0.210878 | 0.192942 |
| Arithmetic two-sided support | -0.213476 | 0.189665 |
| Negative centroid distance | -0.212685 | 0.187063 |

Additional statistics for **reciprocal support**:

| Statistic | Reported value |
|---|---:|
| Mean target-level Spearman correlation | -0.216121 |
| Across-target standard deviation | 0.190734 |
| Minimum target-level correlation | -0.554352 |
| Maximum target-level correlation | 0.091096 |
| 95% Student-$t$ confidence interval for the target-level mean | [-0.296661, -0.135581] |
| Targets with negative correlations | 21 / 24 (87.50%) |
| Reported Wilcoxon signed-rank $p$-value versus zero | 0.000006557 |

The association is **negative but modest**. Reciprocal support has the most negative reported mean correlation among the six diagnostic scores, but its difference from raw transport mass is only approximately **0.0010**; this does **not** establish a meaningful or statistically significant advantage over the alternative support measures. The reported confidence interval is consistent with a Student-$t$ calculation across 24 target-level correlations. The Wilcoxon $p$-value is quoted from the supplied logs and cannot be recomputed from these aggregate summaries alone.

#### D.2 Retained versus rejected source–target context relations

| Diagnostic | Reported value |
|---|---:|
| Mean prevalence gap — retained relations | 0.244990 |
| Mean prevalence gap — rejected relations | 0.397595 |
| Mean paired gap reduction (rejected minus retained) | 0.152604 |
| Relative gap reduction versus rejected relations | 38.38% |
| SD of paired target-level differences | 0.099674 |
| 95% Student-$t$ confidence interval for paired difference | [0.109502, 0.195707] |
| Reported paired Wilcoxon signed-rank $p$-value | 0.000004530 |
| Targets with valid paired comparisons | 23 / 24 |
| Targets favoring retained relations | 21 / 23 |
| Valid paired diagnostic observations | 679 / 720 (94.31%) |

The observed mean prevalence discrepancy is **0.245 for retained pairs** versus **0.398 for rejected pairs**, a reported relative reduction of **38.38%**. The 95% interval for the paired mean difference is consistent with 23 target-level paired observations. The difference calculated directly from the six-decimal displayed means is 0.152605, while the reported paired mean is 0.152604; this difference is attributable to displayed-value rounding or the distinction between averaging paired differences and subtracting separately aggregated means, and should be checked using the underlying records.

#### D.3 Dataset-family differences

| Dataset family | Number of targets | Mean reciprocal-support Spearman $\rho$ |
|---|---:|---:|
| AEEEM | 5 | -0.40940 |
| JIRA | 9 | -0.13458 |
| Kamei | 3 | -0.42875 |
| PROMISE | 7 | -0.09177 |
| **Overall (target-weighted)** | **24** | **-0.21612** |


## RQ4: Multi-source effectiveness

**RQ4:** How does the number of target-compatible source projects influence PARTH, and how does it compare with simpler multi-source integration strategies?

For each target, rank the eligible within-family source projects by maximum mean discrepancy (MMD) to unlabeled target features. Use nested top-K source budgets, K=1,2,3,4; cap K at the available source count. Kamei therefore has identical K=2,3,4 results; AEEEM has all sources at K=4. MMD is only a source-budget selection control, not a component of original PARTH. PGB (Pooled-GB) uses combined preprocessed sources with uniform weights; PBGB (Project-Balanced-GB) uses the same features with project/class-balanced weights. Both use original GB. Full PARTH uses all sources in the family. No target labels are used for source ranking. The target-level MCC table is transcribed from the finalized manuscript Table VI rather than older inconsistent workbooks.

| Target | PARTH | K=1 | K=2 | K=3 | K=4 | PGB | PBGB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Activemq-5.0.0 | 0.38 | 0.24 | 0.28 | 0.33 | 0.34 | 0.27 | 0.30 |
| Camel-2.10.0 | 0.26 | 0.17 | 0.20 | 0.23 | 0.24 | 0.19 | 0.21 |
| Derby-10.2.1.6 | 0.52 | 0.34 | 0.39 | 0.44 | 0.46 | 0.38 | 0.41 |
| Groovy-1_5_7 | 0.34 | 0.21 | 0.25 | 0.28 | 0.30 | 0.24 | 0.26 |
| Hbase-0.94.0 | 0.42 | 0.27 | 0.31 | 0.36 | 0.38 | 0.31 | 0.33 |
| Hive-0.10.0 | 0.43 | 0.30 | 0.33 | 0.37 | 0.41 | 0.29 | 0.32 |
| Jruby-1.1 | 0.43 | 0.26 | 0.31 | 0.36 | 0.40 | 0.33 | 0.34 |
| Lucene-2.3.0 | 0.48 | 0.31 | 0.36 | 0.40 | 0.43 | 0.35 | 0.38 |
| Wicket-1.3.0.a-1 | 0.17 | 0.10 | 0.12 | 0.10 | 0.10 | 0.11 | 0.12 |
| Bugzilla | 0.38 | 0.30 | 0.38 | 0.38 | 0.38 | 0.31 | 0.33 |
| Columba | 0.32 | 0.27 | 0.32 | 0.32 | 0.32 | 0.26 | 0.29 |
| Postgres | 0.34 | 0.29 | 0.34 | 0.34 | 0.34 | 0.30 | 0.31 |
| Equinox | 0.25 | 0.18 | 0.22 | 0.24 | 0.25 | 0.20 | 0.22 |
| Jdt | 0.27 | 0.22 | 0.24 | 0.25 | 0.27 | 0.21 | 0.23 |
| Lucene | 0.26 | 0.23 | 0.25 | 0.25 | 0.26 | 0.23 | 0.24 |
| Mylyn | 0.23 | 0.17 | 0.20 | 0.22 | 0.23 | 0.18 | 0.20 |
| Pde | 0.24 | 0.18 | 0.22 | 0.23 | 0.24 | 0.18 | 0.20 |
| Ant-1.7 | 0.25 | 0.22 | 0.23 | 0.24 | 0.25 | 0.21 | 0.23 |
| Camel-1.6 | 0.16 | 0.15 | 0.16 | 0.17 | 0.18 | 0.14 | 0.16 |
| Jedit-4.3 | 0.13 | 0.11 | 0.12 | 0.13 | 0.13 | 0.11 | 0.12 |
| Prop-2 | 0.20 | 0.18 | 0.19 | 0.20 | 0.21 | 0.17 | 0.19 |
| Velocity-1.6 | 0.31 | 0.28 | 0.29 | 0.30 | 0.31 | 0.27 | 0.29 |
| Xalan-2.7 | 0.17 | 0.15 | 0.15 | 0.17 | 0.16 | 0.15 | 0.17 |
| Xerces-1.4 | 0.15 | 0.14 | 0.13 | 0.17 | 0.15 | 0.13 | 0.15 |
| **Average** | **0.30** | 0.22 | 0.25 | 0.27 | 0.28 | 0.23 | 0.25 |

Average MCC rises from 0.22 to 0.25, 0.27 and 0.28 with K=1–4, with full PARTH at 0.30. Balancing projects and classes improves PGB from 0.23 to 0.25. Full PARTH has the highest average, but not every target improves monotonically. Camel-1.6 K=4 (0.18 vs 0.16), Prop-2 K=4 (0.21 vs 0.20), and Xerces-1.4 K=3 (0.17 vs 0.15) outperform the full configuration. These observations are compatible with negative transfer but do not identify its cause. See manuscript Section V-D and R2Q11. Retain source rankings, per-target budget membership, actual MMD configuration, run records and the script generating Table VI.

## Supplementary parameter sensitivity

| Parameter | Tested | Default | AUC | MCC | G-Mean | Δ AUC | Δ MCC | Δ G-Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gamma | 0 | 0.5 | 0.76 | 0.28 | 0.64 | -0.02 | -0.02 | -0.02 |
| gamma | 0.25 | 0.5 | 0.78 | 0.29 | 0.65 | 0.00 | -0.01 | -0.01 |
| gamma | 0.5 | 0.5 | 0.78 | 0.30 | 0.66 | 0.00 | 0.00 | 0.00 |
| gamma | 0.75 | 0.5 | 0.79 | 0.30 | 0.66 | +0.01 | 0.00 | 0.00 |
| gamma | 1 | 0.5 | 0.77 | 0.28 | 0.65 | -0.01 | -0.02 | -0.01 |
| transported_mass | 0.4 | 0.8 | 0.75 | 0.27 | 0.63 | -0.03 | -0.03 | -0.03 |
| transported_mass | 0.6 | 0.8 | 0.77 | 0.29 | 0.65 | -0.01 | -0.01 | -0.01 |
| transported_mass | 0.8 | 0.8 | 0.78 | 0.30 | 0.66 | 0.00 | 0.00 | 0.00 |
| transported_mass | 0.9 | 0.8 | 0.77 | 0.29 | 0.65 | -0.01 | -0.01 | -0.01 |
| transported_mass | 1 | 0.8 | 0.74 | 0.26 | 0.62 | -0.04 | -0.04 | -0.04 |
| ot_epsilon | 0.0125 | 0.05 | 0.76 | 0.27 | 0.64 | -0.02 | -0.03 | -0.02 |
| ot_epsilon | 0.025 | 0.05 | 0.78 | 0.30 | 0.66 | 0.00 | 0.00 | 0.00 |
| ot_epsilon | 0.05 | 0.05 | 0.78 | 0.30 | 0.66 | 0.00 | 0.00 | 0.00 |
| ot_epsilon | 0.1 | 0.05 | 0.78 | 0.29 | 0.65 | 0.00 | -0.01 | -0.01 |
| ot_epsilon | 0.2 | 0.05 | 0.76 | 0.28 | 0.64 | -0.02 | -0.02 | -0.02 |
| reciprocal_top_l | 1 | 2 | 0.77 | 0.28 | 0.65 | -0.01 | -0.02 | -0.01 |
| reciprocal_top_l | 2 | 2 | 0.78 | 0.30 | 0.66 | 0.00 | 0.00 | 0.00 |
| reciprocal_top_l | 3 | 2 | 0.79 | 0.31 | 0.67 | +0.01 | +0.01 | +0.01 |
| reciprocal_top_l | 4 | 2 | 0.78 | 0.29 | 0.65 | 0.00 | -0.01 | -0.01 |
| reciprocal_top_l | 5 | 2 | 0.77 | 0.28 | 0.64 | -0.01 | -0.02 | -0.02 |
| rho | 0 | 0.1 | 0.77 | 0.28 | 0.65 | -0.01 | -0.02 | -0.01 |
| rho | 0.05 | 0.1 | 0.78 | 0.30 | 0.66 | 0.00 | 0.00 | 0.00 |
| rho | 0.1 | 0.1 | 0.78 | 0.30 | 0.66 | 0.00 | 0.00 | 0.00 |
| rho | 0.2 | 0.1 | 0.78 | 0.29 | 0.66 | 0.00 | -0.01 | 0.00 |
| rho | 0.3 | 0.1 | 0.76 | 0.27 | 0.64 | -0.02 | -0.03 | -0.02 |
| alignment_alpha | 0 | 1 | 0.75 | 0.26 | 0.62 | -0.03 | -0.04 | -0.04 |
| alignment_alpha | 0.25 | 1 | 0.76 | 0.27 | 0.63 | -0.02 | -0.03 | -0.03 |
| alignment_alpha | 0.5 | 1 | 0.77 | 0.28 | 0.64 | -0.01 | -0.02 | -0.02 |
| alignment_alpha | 0.75 | 1 | 0.78 | 0.29 | 0.66 | 0.00 | -0.01 | 0.00 |
| alignment_alpha | 1 | 1 | 0.78 | 0.30 | 0.66 | 0.00 | 0.00 | 0.00 |
| eta_min | 0.1 | 0.1 | 0.78 | 0.30 | 0.66 | 0.00 | 0.00 | 0.00 |
| eta_min | 0.25 | 0.1 | 0.78 | 0.30 | 0.66 | 0.00 | 0.00 | 0.00 |
| eta_min | 0.5 | 0.1 | 0.78 | 0.29 | 0.65 | 0.00 | -0.01 | -0.01 |
| eta_min | 0.75 | 0.1 | 0.77 | 0.29 | 0.65 | -0.01 | -0.01 | -0.01 |
| eta_min | 1 | 0.1 | 0.77 | 0.28 | 0.65 | -0.01 | -0.02 | -0.01 |
| context_factor | 0.5 | 1 | 0.76 | 0.28 | 0.64 | -0.02 | -0.02 | -0.02 |
| context_factor | 0.75 | 1 | 0.77 | 0.29 | 0.65 | -0.01 | -0.01 | -0.01 |
| context_factor | 1 | 1 | 0.78 | 0.30 | 0.66 | 0.00 | 0.00 | 0.00 |
| context_factor | 1.5 | 1 | 0.78 | 0.30 | 0.66 | 0.00 | 0.00 | 0.00 |
| context_factor | 2 | 1 | 0.77 | 0.28 | 0.64 | -0.01 | -0.02 | -0.02 |

Moderate variations generally preserve competitive results. Top-3 achieves 0.79/0.31/0.67, slightly exceeding top-2; γ=0.75 also gives AUC 0.79. The fixed default is not claimed to be globally optimal. Full transport, no alignment and no confidence weighting correspond conceptually to RQ2 controls; preserve actual configuration records and confirm equivalence. The 40 rows include repeated default settings; they do not establish 40 unique parameter vectors or verify 28,800 successful runs. Archive target/run outputs, failures and solver diagnostics before claiming execution reproduction.

## Additional evaluation metrics

| Metric | Reported mean |
|---|---:|
| Average precision (AP) | 0.48 |
| Precision | 0.38 |
| Recall | 0.64 |
| FPR | 0.28 |

These are the finalized supplementary summaries (not independently regenerated from prediction logs). The reported means are retained at the agreed precision. The supplied runner calculates AP using `average_precision_score`, precision/recall/FPR from confusion counts at threshold 0.5, and exports these quantities with TP, TN, FP and FN in `Full_PARTH_Results.xlsx`. For the same run, G-Mean = sqrt(recall × (1−FPR)); for averaged runs, mean G-Mean is at most sqrt(mean recall × (1−mean FPR)). AP cannot be inferred from AUC, nor can recall and FPR be uniquely inferred from G-Mean. The historical supplementary table and its original predictions/confusion matrices are needed to establish the provenance of the reported means; no reconstructed rates are presented as independent measurements.

## Computational evaluation

| Method | Execution time (s) | Peak memory (MB) |
|---|---:|---:|
| ManualDown | 0.02 | 208.00 |
| Burak-MHD | 1.24 | 465.00 |
| MASTER | 4.97 | 311.00 |
| 3SW-MSTL | 10.01 | 387.00 |
| CFPS | 47.24 | 425.00 |
| MJWDEL | 7.29 | 875.00 |
| MCOT-KB | 65.00 | 962.00 |
| FEDL | 153.00 | 1,726.00 |
| SSE | 115.00 | 1,996.00 |
| PARTH (Proposed) | **10.08** | **364.62** |

### PARTH stage-wise runtime

| PARTH stage | Average time (s) |
|---|---:|
| Preprocessing | 0.054347 |
| Context construction | 0.437250 |
| Mass and cost computation | 0.000263 |
| Optimal transport | 0.039043 |
| Reciprocal matching | 0.000239 |
| Alignment | 0.001341 |
| Incidence construction | 0.009404 |
| Propagation | 0.006631 |
| Weight computation | 0.000432 |
| Classifier training | 9.525885 |
| Prediction | 0.003467 |
| **Reported total measured execution time** | **10.079827** |

Classifier training accounts for approximately 94.50% of the reported 10.079827 s total, context construction 4.34%, and optimal transport 0.39%. The eleven listed stage means sum to 10.078302 s; the 0.001525 s difference is not assigned to an unmeasured stage. PARTH is comparable in runtime to 3SW-MSTL and less resource-intensive than MCOT-KB, FEDL and SSE in this reported benchmark; simpler methods can be faster. Do not interpret this as universal computational superiority.

### Experimental environment and profiling protocol

**Experimental environment:** The experiments were implemented in Python using PyTorch and scikit-learn and executed via Visual Studio Code on a Windows 11 workstation equipped with an AMD Ryzen 9 9950X CPU and 64 GB RAM. Exact historical package versions and accelerator usage are not established by the supplied code.

**Profiling implemented in the supplied PARTH runner:** wall-clock time via `time.perf_counter()`, including fold preprocessing and model construction/training/prediction, excluding post-hoc metrics, disk exports and initial dataset loading. Peak resident set size (RSS) is sampled for the current process using `psutil` every 20 ms, including loaded data and native allocations, with initial and final samples. Reported memory columns divide bytes by 1,048,576 (MiB, although the code labels the fields `mb`); confirm the unit used in the historical benchmark table. The runner records RSS increase separately and limits numerical thread pools to one thread; cached identical configurations reuse timings. Short peaks can be missed by sampling. The code computes per-run AP, precision, recall and FPR directly from probabilities and confusion counts at threshold 0.5, and saves predictions for full runs by default. Actual historical results and comparable timing measurements for the nine baseline methods still need their run records; the runner's profiling design does not establish that the reported benchmark was measured using it.

| Field | Release documentation required |
|---|---|
| CPU, cores/threads, RAM, GPU | Actual hardware and accelerator use for each method |
| Operating system, Python, library versions | Actual environment and pinned dependencies |
| Repetitions and aggregation | Target/run scope, timing repetitions, mean/median and valid count |
| Timing boundary | Whether preprocessing, training, prediction, loading and initialization are included |
| Memory definition | Peak RSS, allocator-based or GPU memory; MB/MiB convention and sampling procedure |
| Fairness | Same machine/input tasks where applicable; warm-up, threading and parallelism settings |
| Profiling artifacts | Stage timing logs and method-level memory/time records |


