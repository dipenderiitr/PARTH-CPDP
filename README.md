# PARTH: Project-Aware Reciprocal Transport Hypergraphs for Multi-Source Cross-Project Defect Prediction

This repository contains the implementation, datasets, experimental results, and replication material for **PARTH (Project-Aware Reciprocal Transport Hypergraph)**, a multi-source cross-project defect prediction (CPDP) framework.

PARTH is designed for settings in which a target software project has little or no labeled defect information and prediction knowledge must be transferred from multiple labeled source projects. Instead of treating all source projects or all source instances equally, PARTH preserves source-project identity and models both source and target projects through local contexts. It balances the contribution of different source projects, identifies mutually supported source--target context relationships using reciprocal partial transport, adapts reliable source contexts toward the target, and represents the resulting local and cross-project relationships through a weighted hypergraph. Project-, class-, and confidence-aware source-instance weights are then used during classifier training. Target labels are used only for final evaluation.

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

# Details of Datasets
1. AEEEM dataset :"D’Ambros, Marco, Michele Lanza, and Romain Robbes. "Evaluating defect prediction approaches: a benchmark and an extensive comparison." Empirical Software Engineering 17 (2012): 531-577".

2. JIRA dataset :"Yatish, Suraj, et al. "Mining software defects: Should we consider affected releases?." 2019 IEEE/ACM 41st international conference on software engineering (ICSE). IEEE, 2019".

3. T. Menzies, R. Krishna, and D. Pryor, “The promise repository of empirical software engineering data (2015),” URL http://promisedata.googlecode. com, 2015.

4. L.-q. Chen, C. Wang, and S.-l. Song, “Software defect prediction based on nested-stacking and heterogeneous feature selection,” Complex & Intelligent Systems, vol. 8, no. 4, pp. 3333–3348, 2022.

# Metrics Details of AEEEM Dataset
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

# Metrics Details of JIRA Dataset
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

# Metrics Details of PROMISE Dataset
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

# Metrics Details of Kamei Dataset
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


## RQ1: Comparison with Existing CPDP Methods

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
| Wicket-1.3.0.a-1 | **0.83** | 0.76 | 0.88 | 0.88 | 0.86 | 0.85 | 0.76 | 0.81 | 0.79 | 0.66 |
| Bugzilla | **0.77** | 0.75 | 0.56 | 0.63 | 0.66 | 0.63 | 0.73 | 0.60 | 0.70 | 0.73 |
| Columba | **0.75** | 0.73 | 0.63 | 0.68 | 0.68 | 0.71 | 0.72 | 0.67 | 0.66 | 0.67 |
| Postgres | **0.76** | 0.76 | 0.71 | 0.73 | 0.69 | 0.76 | 0.74 | 0.68 | 0.71 | 0.70 |
| Equinox | **0.72** | 0.70 | 0.71 | 0.67 | 0.68 | 0.71 | 0.63 | 0.67 | 0.65 | 0.64 |
| Jdt | **0.76** | 0.75 | 0.69 | 0.74 | 0.68 | 0.75 | 0.71 | 0.72 | 0.69 | 0.75 |
| Lucene | **0.74** | 0.72 | 0.68 | 0.80 | 0.74 | 0.72 | 0.74 | 0.75 | 0.64 | 0.68 |
| Mylyn | **0.70** | 0.59 | 0.63 | 0.65 | 0.62 | 0.68 | 0.63 | 0.60 | 0.68 | 0.69 |
| Pde | **0.73** | 0.67 | 0.72 | 0.71 | 0.70 | 0.70 | 0.68 | 0.66 | 0.60 | 0.62 |
| Ant-1.7 | **0.74** | 0.70 | 0.70 | 0.72 | 0.80 | 0.80 | 0.66 | 0.73 | 0.76 | 0.72 |
| Camel-1.6 | **0.70** | 0.67 | 0.68 | 0.66 | 0.65 | 0.68 | 0.65 | 0.68 | 0.63 | 0.65 |
| Jedit-4.3 | **0.72** | 0.59 | 0.64 | 0.79 | 0.80 | 0.87 | 0.69 | 0.71 | 0.81 | 0.71 |
| Prop-2 | **0.71** | 0.64 | 0.66 | 0.66 | 0.63 | 0.66 | 0.65 | 0.68 | 0.62 | 0.67 |
| Velocity-1.6 | **0.75** | 0.68 | 0.72 | 0.67 | 0.70 | 0.73 | 0.70 | 0.69 | 0.71 | 0.69 |
| Xalan-2.7 | **0.72** | 0.68 | 0.70 | 0.64 | 0.62 | 0.74 | 0.62 | 0.67 | 0.73 | 0.70 |
| Xerces-1.4 | **0.69** | 0.59 | 0.62 | 0.67 | 0.63 | 0.60 | 0.65 | 0.67 | 0.59 | 0.68 |
| **Average** | **0.78** | 0.73 | 0.72 | 0.74 | 0.73 | 0.75 | 0.73 | 0.71 | 0.71 | 0.69 |

### Target-Level MCC Results

| Target Project | PARTH | CFPS | 3SW-MSTL | Burak-MHD | SSE | MASTER | FEDL | MCOT-KB | MJWDEL | ManualDown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Activemq-5.0.0 | **0.38** | 0.24 | 0.34 | 0.30 | 0.28 | 0.36 | 0.28 | 0.33 | 0.29 | 0.27 |
| Camel-2.10.0 | **0.26** | 0.19 | 0.21 | 0.25 | 0.17 | 0.23 | 0.18 | 0.22 | 0.12 | 0.10 |
| Derby-10.2.1.6 | **0.52** | 0.38 | 0.41 | 0.42 | 0.27 | 0.37 | 0.32 | 0.37 | 0.33 | 0.19 |
| Groovy-1_5_7 | **0.34** | 0.40 | 0.30 | 0.24 | 0.53 | 0.37 | 0.43 | 0.21 | 0.14 | 0.12 |
| Hbase-0.94.0 | **0.42** | 0.40 | 0.36 | 0.35 | 0.32 | 0.34 | 0.40 | 0.28 | 0.29 | 0.24 |
| Hive-0.10.0 | **0.43** | 0.40 | 0.36 | 0.41 | 0.20 | 0.36 | 0.35 | 0.36 | 0.27 | 0.16 |
| Jruby-1.1 | **0.43** | 0.49 | 0.39 | 0.36 | 0.36 | 0.44 | 0.49 | 0.32 | 0.30 | 0.18 |
| Lucene-2.3.0 | **0.48** | 0.32 | 0.33 | 0.32 | 0.24 | 0.26 | 0.30 | 0.22 | 0.25 | 0.14 |
| Wicket-1.3.0.a-1 | **0.17** | 0.15 | 0.14 | 0.32 | 0.31 | 0.29 | 0.23 | 0.31 | 0.24 | 0.21 |
| Bugzilla | **0.38** | 0.21 | 0.07 | 0.24 | 0.19 | 0.06 | 0.14 | 0.22 | 0.35 | 0.17 |
| Columba | **0.32** | 0.30 | 0.23 | 0.29 | 0.18 | 0.26 | 0.27 | 0.28 | 0.25 | 0.11 |
| Postgres | **0.34** | 0.27 | 0.24 | 0.32 | 0.24 | 0.32 | 0.32 | 0.28 | 0.30 | 0.20 |
| Equinox | **0.25** | 0.12 | 0.34 | 0.26 | 0.17 | 0.18 | 0.11 | 0.37 | 0.19 | 0.13 |
| Jdt | **0.27** | 0.24 | 0.20 | 0.22 | 0.11 | 0.26 | 0.18 | 0.25 | 0.13 | 0.25 |
| Lucene | **0.26** | 0.28 | 0.18 | 0.32 | 0.20 | 0.40 | 0.30 | 0.33 | 0.15 | 0.05 |
| Mylyn | **0.23** | 0.16 | 0.16 | 0.21 | 0.12 | 0.17 | 0.15 | 0.17 | 0.20 | 0.20 |
| Pde | **0.24** | 0.21 | 0.22 | 0.22 | 0.19 | 0.22 | 0.16 | 0.23 | 0.14 | 0.13 |
| Ant-1.7 | **0.25** | 0.25 | 0.12 | 0.32 | 0.26 | 0.38 | 0.22 | 0.39 | 0.19 | 0.22 |
| Camel-1.6 | **0.16** | 0.06 | 0.14 | 0.11 | 0.08 | 0.15 | 0.13 | 0.09 | 0.13 | 0.04 |
| Jedit-4.3 | **0.13** | 0.06 | 0.07 | 0.12 | 0.16 | 0.19 | 0.12 | 0.11 | 0.08 | 0.17 |
| Prop-2 | **0.20** | 0.14 | 0.16 | 0.17 | 0.14 | 0.16 | 0.13 | 0.17 | 0.09 | 0.17 |
| Velocity-1.6 | **0.31** | 0.24 | 0.29 | 0.09 | 0.21 | 0.14 | 0.11 | 0.08 | 0.22 | 0.12 |
| Xalan-2.7 | **0.17** | 0.10 | 0.14 | 0.06 | 0.08 | 0.04 | 0.07 | 0.09 | 0.07 | 0.14 |
| Xerces-1.4 | **0.15** | -0.06 | 0.11 | 0.14 | 0.11 | 0.14 | 0.07 | 0.14 | 0.10 | 0.10 |
| **Average** | **0.30** | 0.23 | 0.23 | 0.25 | 0.21 | 0.25 | 0.23 | 0.24 | 0.20 | 0.16 |

### Target-Level G-Mean Results

| Target Project | PARTH | CFPS | 3SW-MSTL | Burak-MHD | SSE | MASTER | FEDL | MCOT-KB | MJWDEL | ManualDown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Activemq-5.0.0 | **0.76** | 0.43 | 0.75 | 0.75 | 0.58 | 0.53 | 0.36 | 0.70 | 0.67 | 0.48 |
| Camel-2.10.0 | **0.68** | 0.48 | 0.62 | 0.65 | 0.26 | 0.51 | 0.46 | 0.74 | 0.58 | 0.36 |
| Derby-10.2.1.6 | **0.78** | 0.50 | 0.68 | 0.72 | 0.40 | 0.61 | 0.44 | 0.59 | 0.65 | 0.52 |
| Groovy-1_5_7 | **0.81** | 0.74 | 0.75 | 0.77 | 0.63 | 0.80 | 0.72 | 0.65 | 0.66 | 0.41 |
| Hbase-0.94.0 | **0.75** | 0.78 | 0.73 | 0.72 | 0.47 | 0.69 | 0.69 | 0.59 | 0.64 | 0.29 |
| Hive-0.10.0 | **0.75** | 0.59 | 0.69 | 0.73 | 0.49 | 0.66 | 0.52 | 0.69 | 0.67 | 0.45 |
| Jruby-1.1 | **0.82** | 0.81 | 0.77 | 0.76 | 0.48 | 0.80 | 0.79 | 0.63 | 0.69 | 0.56 |
| Lucene-2.3.0 | **0.68** | 0.40 | 0.64 | 0.65 | 0.46 | 0.45 | 0.39 | 0.51 | 0.62 | 0.38 |
| Wicket-1.3.0.a-1 | **0.57** | 0.70 | 0.52 | 0.80 | 0.52 | 0.54 | 0.66 | 0.70 | 0.71 | 0.43 |
| Bugzilla | **0.64** | 0.40 | 0.53 | 0.56 | 0.52 | 0.50 | 0.55 | 0.55 | 0.58 | 0.31 |
| Columba | **0.65** | 0.61 | 0.58 | 0.63 | 0.46 | 0.52 | 0.57 | 0.59 | 0.61 | 0.50 |
| Postgres | **0.68** | 0.50 | 0.63 | 0.61 | 0.54 | 0.53 | 0.65 | 0.66 | 0.65 | 0.40 |
| Equinox | **0.61** | 0.30 | 0.56 | 0.57 | 0.48 | 0.39 | 0.40 | 0.57 | 0.57 | 0.55 |
| Jdt | **0.64** | 0.70 | 0.64 | 0.59 | 0.44 | 0.71 | 0.56 | 0.68 | 0.65 | 0.34 |
| Lucene | **0.66** | 0.34 | 0.44 | 0.70 | 0.52 | 0.54 | 0.31 | 0.72 | 0.60 | 0.46 |
| Mylyn | **0.63** | 0.32 | 0.58 | 0.52 | 0.39 | 0.32 | 0.47 | 0.57 | 0.60 | 0.42 |
| Pde | **0.67** | 0.43 | 0.65 | 0.62 | 0.50 | 0.49 | 0.49 | 0.63 | 0.58 | 0.27 |
| Ant-1.7 | **0.64** | 0.64 | 0.29 | 0.68 | 0.61 | 0.62 | 0.61 | 0.67 | 0.59 | 0.49 |
| Camel-1.6 | **0.57** | 0.49 | 0.52 | 0.55 | 0.43 | 0.49 | 0.55 | 0.56 | 0.50 | 0.37 |
| Jedit-4.3 | **0.53** | 0.50 | 0.62 | 0.60 | 0.57 | 0.82 | 0.63 | 0.60 | 0.54 | 0.44 |
| Prop-2 | **0.60** | 0.57 | 0.58 | 0.54 | 0.52 | 0.55 | 0.38 | 0.58 | 0.53 | 0.58 |
| Velocity-1.6 | **0.64** | 0.52 | 0.62 | 0.53 | 0.55 | 0.51 | 0.54 | 0.56 | 0.58 | 0.33 |
| Xalan-2.7 | **0.61** | 0.35 | 0.60 | 0.47 | 0.49 | 0.36 | 0.38 | 0.48 | 0.53 | 0.39 |
| Xerces-1.4 | **0.48** | 0.41 | 0.52 | 0.46 | 0.56 | 0.33 | 0.15 | 0.54 | 0.44 | 0.50 |
| **Average** | **0.66** | 0.52 | 0.60 | 0.63 | 0.49 | 0.55 | 0.51 | 0.61 | 0.60 | 0.43 |


## RQ2: Contribution of PARTH Components

### Evaluation Protocol and Original Classifier

The RQ2 experiments use the same 24 target projects from JIRA, Kamei, AEEEM, and PROMISE under the within-family, leave-one-project-out cross-project defect prediction protocol. The manuscript specifies 30 runs per target, with target defect labels reserved for final evaluation. For the original seven ablations, one component is removed or replaced while the remainder of the PARTH pipeline is retained.

**Gradient Boosting (GB) is the original and default PARTH classifier.** Accordingly, **`PARTH`** always denotes the complete PARTH representation, its project-, class-, and confidence-aware training weights, and the original scikit-learn `GradientBoostingClassifier` (100 estimators; decision threshold 0.5). **`PARTH-RF`** and **`PARTH-LR`** are *additional controlled variants*: they retain the PARTH representation and weighting strategy but replace GB with Random Forest (RF) or Logistic Regression (LR). They are not replacements for the original GB-based PARTH method. Likewise, `Pooled-GB` and `Project-Class-Balanced-GB` are GB-based comparison controls, not the full PARTH method.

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

**Classifier-controlled comparisons:** The representation/training setting is evaluated separately under GB, RF, and LR.

| Representation and training-weight control | Gradient Boosting (GB) | Random Forest (RF) | Logistic Regression (LR) |
|---|---|---|---|
| Pooled preprocessed features; uniform weights | `Pooled-GB` | `Pooled-RF` | `Pooled-LR` |
| Pooled preprocessed features; project/class-balanced weights | `Project-Class-Balanced-GB` | `Project-Class-Balanced-RF` | `Project-Class-Balanced-LR` |
| Complete PARTH representation and source weights | **`PARTH` (original classifier)** | `PARTH-RF` (control) | `PARTH-LR` (control) |

These comparisons isolate the effect of the PARTH representation and weighting strategy from the choice of downstream classifier. Results are interpreted as aggregate descriptive comparisons, rather than claims of significance without paired run-level inference.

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
| w/o Weighting | 0.74 | 0.26 | 0.63 |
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
| Pooled-GB | 0.72 | 0.21 | 0.54 |
| Pooled-LR | 0.72 | 0.19 | 0.54 |
| Pooled-RF | 0.72 | 0.21 | 0.54 |
| Project-Class-Balanced-GB | 0.74 | 0.24 | 0.59 |
| Project-Class-Balanced-LR | 0.74 | 0.23 | 0.58 |
| Project-Class-Balanced-RF | 0.75 | 0.24 | 0.59 |

### Interpretation of the Controlled Experiments

**Original component ablations.** The seven original ablations all have lower mean AUC, MCC, and G-Mean than the complete PARTH framework. Removing local contexts has the largest overall reduction among these seven ablations (approximately 0.048 AUC, 0.076 MCC, and 0.103 G-Mean); removing reciprocal assessment decreases the same measures by approximately 0.039, 0.054, and 0.059. These are absolute differences between aggregate means, not relative percentage changes.

**Granular weighting.** The complete project + class + confidence weighting configuration achieves mean AUC/MCC/G-Mean of approximately **0.776/0.295/0.661**, compared with **0.745/0.259/0.626** under uniform weights. Each weighting factor has a positive average main effect over the factorial configurations. The full combination also has the highest average performance among the eight combinations. These descriptive results support retaining the three mechanisms, without requiring that each factor be advantageous for every individual project or proving positive statistical interactions.

**Relational representation.** The complete PARTH hypergraph achieves approximately **0.776/0.295/0.661**, versus **0.762/0.284/0.634** for first-order propagation, the strongest of the five tested simpler representation controls on the three aggregate measures. Comparisons with local-only and cross-domain-only hypergraphs, a k-NN graph, and centroid augmentation further support combining local and cross-project relationships. The outcome does not imply universal superiority over all graph constructions or at every individual target.

**Classifier controls.** With the original **GB** classifier, full PARTH achieves approximately **0.776/0.295/0.661**; the project/class-balanced pooled GB control achieves **0.745/0.244/0.589**, and the uniform-weight pooled GB control achieves **0.724/0.211/0.544**. Corresponding comparisons under RF and LR also favor the PARTH-based configuration on average. **PARTH-RF** (approximately **0.773/0.292/0.658**) and **PARTH-LR** (approximately **0.765/0.280/0.652**) are robustness controls; neither changes the original PARTH classifier from GB. Some target-specific exceptions occur, so these comparisons should not be interpreted as uniform target-level wins.

*Numerical precision:* The 24-project averages are calculated from the underlying workbook values before rounding. Individual target scores and displayed aggregate values below are rounded **independently to two decimal places**. Thus, a tie at displayed precision (e.g., the G-Mean of PARTH and PARTH-RF, both shown as 0.66) does not imply that their full-precision averages are equal.

### Target-Level AUC Results

| Target Project | PARTH | w/o Context | w/o Project Mass | Balanced OT | w/o Reciprocal | w/o Alignment | w/o Hypergraph | w/o Weighting | Project Weight Only | Class Weight Only | Confidence Weight Only | Project + Class Weight | Project + Confidence Weight | Class + Confidence Weight | Local-only Hypergraph | Cross-domain-only Hypergraph | k-NN Graph | Centroid Augmentation | First-order Propagation | PARTH-LR | PARTH-RF | Pooled-GB | Pooled-LR | Pooled-RF | Project-Class-Balanced-GB | Project-Class-Balanced-LR | Project-Class-Balanced-RF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Activemq-5.0.0 | **0.83** | 0.76 | 0.77 | 0.77 | 0.78 | 0.76 | 0.77 | 0.79 | 0.80 | 0.80 | 0.81 | 0.81 | 0.82 | 0.82 | 0.79 | 0.78 | 0.81 | 0.76 | 0.76 | 0.81 | 0.82 | 0.76 | 0.73 | 0.76 | 0.76 | 0.73 | 0.78 |
| Camel-2.10.0 | 0.82 | 0.78 | 0.78 | 0.79 | 0.80 | 0.78 | 0.78 | 0.80 | 0.79 | 0.81 | 0.81 | 0.81 | 0.81 | 0.82 | 0.79 | 0.79 | 0.79 | 0.78 | 0.79 | **0.83** | **0.83** | 0.77 | 0.79 | 0.78 | 0.78 | 0.79 | 0.79 |
| Derby-10.2.1.6 | **0.85** | 0.81 | 0.82 | 0.82 | 0.81 | 0.82 | 0.81 | 0.82 | 0.82 | **0.85** | 0.83 | **0.85** | 0.83 | **0.85** | **0.85** | 0.83 | 0.84 | 0.82 | **0.85** | **0.85** | 0.84 | 0.78 | 0.80 | 0.77 | 0.80 | 0.79 | 0.79 |
| Groovy-1_5_7 | 0.86 | 0.86 | 0.86 | 0.86 | 0.85 | 0.84 | 0.85 | 0.85 | 0.85 | 0.86 | 0.87 | 0.86 | 0.87 | 0.87 | 0.84 | 0.87 | 0.85 | 0.86 | **0.89** | 0.86 | 0.86 | 0.86 | 0.86 | 0.88 | 0.85 | 0.85 | 0.84 |
| Hbase-0.94.0 | 0.85 | 0.82 | 0.82 | 0.82 | 0.81 | 0.82 | 0.82 | 0.83 | 0.83 | 0.82 | 0.83 | 0.83 | 0.84 | 0.84 | 0.84 | 0.83 | 0.83 | 0.81 | **0.87** | 0.85 | 0.84 | 0.80 | 0.81 | 0.80 | 0.81 | 0.82 | 0.81 |
| Hive-0.10.0 | **0.86** | 0.82 | 0.83 | 0.83 | 0.82 | 0.82 | 0.83 | 0.83 | 0.84 | 0.84 | 0.83 | 0.85 | 0.85 | 0.84 | 0.84 | **0.86** | 0.84 | 0.83 | 0.84 | 0.85 | 0.85 | 0.82 | 0.81 | 0.81 | 0.83 | 0.83 | 0.84 |
| Jruby-1.1 | 0.91 | 0.88 | 0.87 | 0.87 | 0.88 | 0.87 | 0.87 | 0.87 | 0.88 | 0.88 | 0.88 | 0.89 | 0.90 | 0.89 | 0.88 | **0.92** | 0.88 | 0.88 | 0.89 | 0.89 | 0.90 | 0.91 | 0.89 | 0.91 | **0.92** | 0.90 | 0.90 |
| Lucene-2.3.0 | 0.85 | 0.84 | 0.85 | 0.85 | 0.83 | 0.85 | 0.85 | 0.83 | 0.84 | 0.83 | 0.83 | 0.85 | 0.85 | 0.84 | 0.84 | **0.87** | 0.85 | 0.86 | **0.87** | 0.82 | 0.84 | **0.87** | 0.86 | **0.87** | 0.84 | 0.82 | 0.83 |
| Wicket-1.3.0.a-1 | 0.83 | 0.81 | 0.81 | 0.80 | 0.77 | 0.80 | 0.81 | 0.81 | 0.81 | 0.80 | 0.82 | 0.81 | 0.83 | 0.82 | 0.80 | 0.82 | 0.80 | 0.83 | **0.85** | 0.84 | 0.82 | 0.80 | 0.80 | 0.80 | 0.83 | 0.82 | 0.80 |
| Bugzilla | 0.77 | 0.69 | 0.72 | 0.74 | 0.72 | 0.73 | 0.72 | 0.73 | 0.75 | 0.75 | 0.75 | 0.76 | 0.77 | 0.76 | **0.78** | 0.74 | 0.74 | 0.74 | 0.74 | 0.74 | 0.77 | 0.68 | 0.66 | 0.67 | 0.70 | 0.68 | 0.72 |
| Columba | **0.75** | 0.71 | 0.72 | 0.72 | 0.72 | 0.73 | 0.72 | 0.71 | 0.73 | 0.72 | 0.71 | 0.74 | 0.73 | 0.73 | **0.75** | 0.71 | 0.73 | 0.72 | 0.71 | 0.72 | **0.75** | 0.70 | 0.69 | 0.70 | 0.71 | 0.69 | 0.71 |
| Postgres | **0.76** | 0.67 | 0.72 | 0.72 | 0.70 | 0.74 | 0.72 | 0.72 | 0.73 | 0.74 | 0.73 | 0.75 | 0.74 | 0.74 | **0.76** | 0.73 | 0.74 | 0.72 | 0.74 | 0.75 | **0.76** | 0.68 | 0.66 | 0.68 | 0.72 | 0.71 | 0.72 |
| Equinox | 0.72 | 0.65 | 0.68 | 0.68 | 0.67 | 0.69 | 0.68 | 0.68 | 0.70 | 0.69 | 0.68 | 0.72 | 0.70 | 0.69 | 0.73 | 0.70 | 0.68 | 0.69 | 0.71 | 0.72 | **0.75** | 0.65 | 0.64 | 0.68 | 0.70 | 0.70 | 0.73 |
| Jdt | 0.76 | 0.70 | 0.72 | 0.72 | 0.71 | 0.73 | 0.72 | 0.72 | 0.73 | 0.72 | 0.74 | 0.73 | 0.75 | 0.75 | 0.71 | 0.73 | 0.71 | 0.73 | 0.75 | 0.76 | **0.78** | 0.69 | 0.69 | 0.73 | 0.73 | 0.75 | 0.76 |
| Lucene | **0.74** | 0.68 | 0.70 | 0.70 | 0.69 | 0.72 | 0.70 | 0.70 | 0.70 | 0.69 | 0.70 | 0.71 | 0.71 | 0.71 | 0.71 | 0.71 | 0.70 | 0.73 | 0.71 | **0.74** | **0.74** | 0.69 | 0.70 | 0.68 | 0.71 | 0.72 | 0.71 |
| Mylyn | 0.70 | 0.65 | 0.67 | 0.67 | 0.66 | 0.67 | 0.67 | 0.67 | 0.69 | 0.68 | 0.67 | **0.71** | 0.69 | 0.68 | 0.66 | 0.69 | 0.70 | 0.67 | 0.69 | 0.69 | 0.69 | 0.66 | 0.65 | 0.65 | 0.69 | 0.68 | 0.69 |
| Pde | 0.73 | 0.67 | 0.69 | 0.69 | 0.68 | 0.71 | 0.69 | 0.69 | 0.71 | 0.71 | 0.70 | 0.72 | 0.72 | 0.72 | 0.72 | 0.70 | 0.67 | 0.70 | 0.73 | 0.69 | **0.74** | 0.66 | 0.62 | 0.67 | 0.68 | 0.64 | 0.69 |
| Ant-1.7 | 0.74 | 0.68 | 0.70 | 0.70 | 0.69 | 0.71 | 0.70 | 0.70 | 0.71 | 0.73 | 0.72 | 0.73 | 0.72 | 0.74 | 0.72 | 0.70 | 0.70 | 0.69 | 0.73 | 0.73 | **0.75** | 0.66 | 0.65 | 0.67 | 0.69 | 0.67 | 0.71 |
| Camel-1.6 | 0.70 | 0.65 | 0.67 | 0.67 | 0.67 | 0.67 | 0.67 | 0.67 | 0.69 | 0.68 | 0.68 | 0.69 | 0.69 | 0.69 | **0.71** | 0.68 | 0.69 | 0.68 | **0.71** | 0.67 | 0.69 | 0.64 | 0.60 | 0.64 | 0.67 | 0.65 | 0.67 |
| Jedit-4.3 | **0.72** | 0.67 | 0.69 | 0.69 | 0.68 | 0.69 | 0.69 | 0.69 | 0.70 | 0.71 | 0.69 | **0.72** | 0.70 | 0.71 | 0.69 | 0.70 | 0.70 | 0.71 | 0.68 | 0.70 | 0.71 | 0.66 | 0.63 | 0.64 | 0.69 | 0.67 | 0.67 |
| Prop-2 | **0.71** | 0.66 | 0.68 | 0.68 | 0.67 | 0.68 | 0.68 | 0.68 | 0.70 | 0.69 | 0.70 | 0.70 | **0.71** | **0.71** | 0.68 | 0.67 | 0.69 | 0.68 | 0.69 | **0.71** | 0.70 | 0.68 | 0.66 | 0.67 | 0.69 | 0.69 | 0.68 |
| Velocity-1.6 | **0.75** | 0.69 | 0.71 | 0.71 | 0.70 | 0.72 | 0.71 | 0.71 | 0.74 | 0.73 | 0.72 | **0.75** | 0.74 | 0.73 | 0.74 | 0.73 | 0.71 | 0.71 | 0.73 | 0.71 | 0.73 | 0.69 | 0.64 | 0.67 | 0.71 | 0.67 | 0.69 |
| Xalan-2.7 | 0.72 | 0.68 | 0.69 | 0.69 | 0.69 | 0.69 | 0.69 | 0.69 | 0.71 | 0.70 | 0.70 | 0.71 | 0.71 | 0.70 | 0.71 | 0.71 | 0.70 | **0.73** | 0.69 | **0.73** | 0.71 | 0.69 | 0.69 | 0.69 | 0.71 | 0.72 | 0.70 |
| Xerces-1.4 | **0.69** | 0.64 | 0.66 | 0.66 | 0.65 | 0.66 | 0.66 | 0.66 | 0.66 | 0.67 | 0.66 | 0.67 | 0.67 | 0.68 | **0.69** | 0.64 | **0.69** | 0.65 | 0.66 | 0.68 | 0.68 | 0.60 | 0.59 | 0.57 | 0.65 | 0.65 | 0.64 |
| **Average** | **0.78** | 0.73 | 0.74 | 0.74 | 0.74 | 0.75 | 0.74 | 0.74 | 0.75 | 0.75 | 0.75 | 0.77 | 0.76 | 0.76 | 0.76 | 0.75 | 0.75 | 0.75 | 0.76 | 0.76 | 0.77 | 0.72 | 0.72 | 0.72 | 0.74 | 0.74 | 0.75 |

### Target-Level MCC Results

| Target Project | PARTH | w/o Context | w/o Project Mass | Balanced OT | w/o Reciprocal | w/o Alignment | w/o Hypergraph | w/o Weighting | Project Weight Only | Class Weight Only | Confidence Weight Only | Project + Class Weight | Project + Confidence Weight | Class + Confidence Weight | Local-only Hypergraph | Cross-domain-only Hypergraph | k-NN Graph | Centroid Augmentation | First-order Propagation | PARTH-LR | PARTH-RF | Pooled-GB | Pooled-LR | Pooled-RF | Project-Class-Balanced-GB | Project-Class-Balanced-LR | Project-Class-Balanced-RF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Activemq-5.0.0 | 0.38 | 0.30 | 0.32 | 0.32 | 0.33 | 0.31 | 0.32 | 0.36 | 0.35 | 0.36 | 0.38 | 0.36 | 0.38 | 0.38 | 0.31 | 0.28 | 0.37 | 0.30 | 0.31 | 0.36 | **0.39** | 0.28 | 0.24 | 0.28 | 0.31 | 0.28 | 0.35 |
| Camel-2.10.0 | 0.26 | 0.21 | 0.23 | 0.21 | 0.22 | 0.22 | 0.22 | 0.23 | 0.21 | 0.23 | 0.24 | 0.22 | 0.24 | 0.25 | 0.23 | 0.22 | 0.22 | 0.18 | **0.28** | 0.24 | 0.27 | 0.16 | 0.15 | 0.16 | 0.17 | 0.13 | 0.17 |
| Derby-10.2.1.6 | 0.52 | 0.44 | 0.46 | 0.45 | 0.46 | 0.46 | 0.46 | 0.48 | 0.49 | 0.50 | 0.49 | 0.51 | 0.49 | 0.51 | 0.50 | 0.46 | 0.48 | 0.49 | 0.53 | **0.56** | 0.51 | 0.42 | 0.49 | 0.41 | 0.45 | 0.50 | 0.43 |
| Groovy-1_5_7 | 0.34 | 0.31 | 0.30 | 0.31 | 0.27 | 0.30 | 0.31 | 0.29 | 0.30 | 0.30 | 0.32 | 0.31 | 0.33 | 0.33 | 0.29 | 0.34 | 0.31 | 0.34 | **0.37** | 0.34 | 0.35 | 0.28 | 0.29 | 0.31 | 0.28 | 0.29 | 0.28 |
| Hbase-0.94.0 | 0.42 | 0.37 | 0.37 | 0.38 | 0.31 | 0.39 | 0.38 | 0.37 | 0.36 | 0.37 | 0.38 | 0.38 | 0.39 | 0.39 | 0.40 | 0.40 | 0.37 | 0.36 | **0.44** | 0.41 | 0.43 | 0.35 | 0.35 | 0.37 | 0.35 | 0.36 | 0.35 |
| Hive-0.10.0 | 0.43 | 0.39 | 0.39 | 0.38 | 0.38 | 0.39 | 0.39 | 0.39 | 0.40 | 0.40 | 0.39 | 0.42 | 0.41 | 0.40 | 0.41 | 0.43 | **0.45** | 0.38 | 0.43 | 0.37 | **0.45** | 0.43 | 0.37 | **0.45** | 0.42 | 0.38 | 0.43 |
| Jruby-1.1 | 0.43 | 0.36 | 0.36 | 0.36 | 0.35 | 0.38 | 0.35 | 0.37 | 0.38 | 0.38 | 0.37 | 0.40 | 0.39 | 0.39 | 0.36 | 0.41 | 0.40 | 0.38 | 0.41 | 0.43 | **0.44** | 0.34 | 0.33 | 0.35 | 0.42 | 0.42 | 0.42 |
| Lucene-2.3.0 | 0.48 | 0.45 | 0.45 | 0.49 | 0.41 | 0.47 | 0.47 | 0.45 | 0.48 | 0.47 | 0.45 | 0.49 | 0.48 | 0.46 | 0.49 | **0.51** | 0.48 | 0.47 | 0.47 | 0.41 | 0.46 | 0.50 | 0.44 | 0.47 | 0.48 | 0.41 | 0.47 |
| Wicket-1.3.0.a-1 | 0.17 | 0.11 | 0.13 | 0.13 | 0.07 | 0.13 | 0.13 | 0.15 | 0.15 | 0.15 | 0.15 | 0.15 | 0.16 | 0.16 | 0.14 | **0.18** | 0.14 | 0.17 | 0.17 | 0.14 | 0.15 | 0.09 | 0.06 | 0.07 | 0.09 | 0.04 | 0.05 |
| Bugzilla | 0.38 | 0.29 | 0.35 | 0.35 | 0.33 | 0.34 | 0.34 | 0.35 | 0.35 | 0.37 | 0.38 | 0.37 | 0.37 | **0.39** | 0.36 | 0.36 | 0.35 | 0.32 | 0.34 | 0.35 | 0.38 | 0.24 | 0.21 | 0.23 | 0.31 | 0.28 | 0.30 |
| Columba | **0.32** | 0.21 | 0.29 | 0.29 | 0.28 | 0.29 | 0.29 | 0.28 | 0.29 | 0.29 | 0.28 | 0.31 | 0.30 | 0.30 | **0.32** | 0.27 | 0.30 | 0.29 | 0.22 | 0.28 | 0.31 | 0.23 | 0.20 | 0.22 | 0.27 | 0.23 | 0.23 |
| Postgres | 0.34 | 0.22 | 0.30 | 0.30 | 0.28 | 0.35 | 0.31 | 0.30 | 0.30 | 0.33 | 0.30 | 0.33 | 0.30 | 0.33 | 0.32 | 0.33 | 0.30 | **0.37** | 0.35 | 0.33 | 0.33 | 0.20 | 0.18 | 0.23 | 0.28 | 0.28 | 0.28 |
| Equinox | 0.25 | 0.15 | 0.21 | 0.21 | 0.20 | 0.22 | 0.21 | 0.21 | 0.25 | 0.22 | 0.20 | 0.26 | 0.24 | 0.21 | 0.26 | 0.23 | 0.21 | 0.23 | 0.24 | **0.31** | 0.26 | 0.12 | 0.16 | 0.15 | 0.22 | 0.30 | 0.22 |
| Jdt | 0.27 | 0.17 | 0.23 | 0.22 | 0.21 | 0.25 | 0.22 | 0.22 | 0.25 | 0.23 | 0.24 | 0.26 | 0.26 | 0.25 | 0.23 | 0.26 | 0.24 | 0.25 | 0.24 | 0.25 | **0.32** | 0.11 | 0.09 | 0.19 | 0.18 | 0.17 | 0.24 |
| Lucene | 0.26 | 0.16 | 0.22 | 0.22 | 0.21 | 0.24 | 0.22 | 0.22 | 0.23 | 0.21 | 0.25 | 0.23 | 0.26 | 0.25 | 0.24 | 0.23 | 0.21 | 0.21 | 0.21 | **0.27** | 0.23 | 0.16 | 0.17 | 0.11 | 0.19 | 0.20 | 0.18 |
| Mylyn | 0.23 | 0.15 | 0.21 | 0.20 | 0.19 | 0.20 | 0.20 | 0.20 | 0.21 | 0.22 | 0.19 | 0.23 | 0.21 | 0.21 | 0.21 | 0.24 | **0.25** | 0.21 | 0.22 | 0.24 | 0.22 | 0.15 | 0.15 | 0.14 | 0.21 | 0.23 | 0.23 |
| Pde | 0.24 | 0.14 | 0.20 | 0.20 | 0.19 | 0.22 | 0.20 | 0.20 | 0.20 | 0.20 | 0.23 | 0.20 | 0.23 | 0.23 | 0.22 | 0.19 | 0.21 | 0.21 | 0.25 | 0.17 | **0.26** | 0.09 | 0.02 | 0.09 | 0.15 | 0.08 | 0.17 |
| Ant-1.7 | 0.25 | 0.15 | 0.21 | 0.21 | 0.20 | 0.23 | 0.21 | 0.21 | 0.22 | 0.25 | 0.24 | 0.25 | 0.24 | **0.27** | 0.24 | 0.22 | 0.21 | 0.16 | 0.25 | 0.23 | 0.25 | 0.12 | 0.10 | 0.12 | 0.17 | 0.13 | 0.17 |
| Camel-1.6 | 0.16 | 0.09 | 0.14 | 0.14 | 0.13 | 0.13 | 0.14 | 0.14 | 0.14 | 0.17 | 0.14 | 0.16 | 0.14 | 0.17 | **0.18** | 0.12 | 0.13 | 0.16 | 0.17 | 0.16 | **0.18** | 0.12 | 0.10 | 0.14 | 0.12 | 0.15 | 0.16 |
| Jedit-4.3 | **0.13** | 0.06 | 0.11 | 0.11 | 0.10 | 0.10 | 0.11 | 0.10 | 0.12 | 0.12 | 0.12 | **0.13** | **0.13** | **0.13** | **0.13** | 0.10 | 0.12 | 0.08 | 0.12 | 0.10 | 0.09 | 0.04 | -0.01 | -0.01 | 0.07 | 0.05 | 0.01 |
| Prop-2 | 0.20 | 0.13 | 0.18 | 0.18 | 0.17 | 0.17 | 0.18 | 0.17 | 0.17 | 0.18 | 0.20 | 0.18 | 0.20 | **0.21** | 0.18 | 0.14 | 0.15 | 0.15 | 0.18 | 0.19 | 0.17 | 0.17 | 0.15 | 0.14 | 0.17 | 0.14 | 0.14 |
| Velocity-1.6 | 0.31 | 0.22 | 0.26 | 0.26 | 0.25 | 0.29 | 0.26 | 0.26 | 0.30 | 0.27 | 0.26 | 0.31 | 0.30 | 0.27 | 0.28 | 0.32 | 0.27 | 0.29 | **0.34** | 0.24 | 0.27 | 0.22 | 0.15 | 0.20 | 0.25 | 0.19 | 0.21 |
| Xalan-2.7 | 0.17 | 0.11 | 0.15 | 0.15 | 0.14 | 0.14 | 0.15 | 0.15 | 0.16 | 0.16 | 0.17 | 0.17 | **0.18** | 0.17 | 0.15 | 0.16 | 0.13 | 0.16 | 0.17 | 0.17 | 0.17 | 0.16 | 0.16 | 0.16 | 0.17 | 0.17 | 0.17 |
| Xerces-1.4 | 0.15 | 0.07 | 0.13 | 0.13 | 0.11 | 0.12 | 0.12 | 0.12 | 0.11 | 0.11 | 0.15 | 0.10 | 0.15 | 0.15 | 0.12 | 0.08 | 0.13 | 0.12 | 0.10 | **0.16** | 0.13 | 0.08 | 0.08 | 0.04 | 0.13 | 0.12 | 0.11 |
| **Average** | **0.30** | 0.22 | 0.26 | 0.26 | 0.24 | 0.26 | 0.26 | 0.26 | 0.27 | 0.27 | 0.27 | 0.28 | 0.28 | 0.28 | 0.27 | 0.27 | 0.27 | 0.26 | 0.28 | 0.28 | 0.29 | 0.21 | 0.19 | 0.21 | 0.24 | 0.23 | 0.24 |

### Target-Level G-Mean Results

| Target Project | PARTH | w/o Context | w/o Project Mass | Balanced OT | w/o Reciprocal | w/o Alignment | w/o Hypergraph | w/o Weighting | Project Weight Only | Class Weight Only | Confidence Weight Only | Project + Class Weight | Project + Confidence Weight | Class + Confidence Weight | Local-only Hypergraph | Cross-domain-only Hypergraph | k-NN Graph | Centroid Augmentation | First-order Propagation | PARTH-LR | PARTH-RF | Pooled-GB | Pooled-LR | Pooled-RF | Project-Class-Balanced-GB | Project-Class-Balanced-LR | Project-Class-Balanced-RF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Activemq-5.0.0 | 0.76 | 0.72 | 0.72 | 0.72 | 0.73 | 0.71 | 0.72 | 0.74 | 0.74 | 0.75 | 0.77 | 0.74 | 0.77 | 0.77 | 0.71 | 0.72 | **0.81** | 0.72 | 0.66 | 0.74 | 0.79 | 0.75 | 0.73 | 0.80 | 0.71 | 0.67 | 0.77 |
| Camel-2.10.0 | 0.68 | 0.62 | 0.61 | 0.61 | 0.60 | 0.64 | 0.61 | 0.62 | 0.64 | 0.66 | 0.62 | 0.68 | 0.64 | 0.66 | 0.57 | 0.64 | 0.60 | 0.61 | 0.62 | **0.71** | 0.70 | 0.59 | 0.64 | 0.63 | 0.58 | 0.60 | 0.60 |
| Derby-10.2.1.6 | 0.78 | 0.70 | 0.72 | 0.72 | 0.73 | 0.72 | 0.72 | 0.74 | 0.71 | 0.77 | 0.75 | 0.75 | 0.73 | 0.79 | 0.77 | 0.73 | 0.74 | 0.76 | **0.81** | **0.81** | 0.74 | 0.62 | 0.69 | 0.56 | 0.70 | 0.73 | 0.66 |
| Groovy-1_5_7 | 0.81 | 0.79 | 0.78 | 0.79 | 0.78 | 0.78 | 0.79 | 0.77 | 0.79 | 0.79 | 0.80 | 0.80 | 0.81 | 0.81 | 0.74 | 0.82 | 0.78 | 0.82 | **0.84** | 0.79 | 0.82 | 0.78 | 0.76 | 0.80 | 0.73 | 0.71 | 0.73 |
| Hbase-0.94.0 | 0.75 | 0.71 | 0.71 | 0.71 | 0.67 | 0.72 | 0.71 | 0.71 | 0.73 | 0.70 | 0.72 | 0.73 | 0.75 | 0.72 | 0.75 | **0.79** | 0.73 | 0.69 | 0.73 | 0.75 | 0.75 | 0.64 | 0.66 | 0.66 | 0.66 | 0.68 | 0.66 |
| Hive-0.10.0 | 0.75 | 0.73 | 0.72 | 0.72 | 0.73 | 0.72 | 0.72 | 0.72 | 0.73 | 0.71 | 0.72 | 0.73 | 0.74 | 0.72 | 0.72 | **0.76** | 0.73 | 0.70 | 0.74 | 0.73 | 0.73 | 0.69 | 0.66 | 0.68 | 0.73 | 0.73 | 0.73 |
| Jruby-1.1 | **0.82** | 0.77 | 0.76 | 0.76 | 0.76 | 0.77 | 0.76 | 0.77 | 0.78 | 0.79 | 0.77 | 0.81 | 0.78 | 0.79 | 0.75 | 0.75 | 0.78 | 0.76 | **0.82** | **0.82** | 0.79 | 0.72 | 0.71 | 0.69 | 0.78 | 0.81 | 0.76 |
| Lucene-2.3.0 | 0.68 | 0.68 | 0.65 | 0.69 | 0.62 | 0.68 | 0.67 | 0.67 | 0.68 | 0.66 | 0.66 | 0.68 | 0.68 | 0.65 | 0.63 | 0.68 | 0.66 | 0.71 | 0.70 | 0.68 | 0.66 | 0.73 | **0.74** | 0.71 | 0.72 | 0.72 | 0.69 |
| Wicket-1.3.0.a-1 | 0.57 | 0.50 | 0.53 | 0.54 | 0.46 | 0.53 | 0.53 | 0.55 | 0.56 | 0.54 | 0.57 | 0.55 | **0.58** | 0.56 | 0.56 | **0.58** | 0.55 | 0.56 | 0.56 | 0.55 | 0.57 | 0.49 | 0.45 | 0.50 | 0.51 | 0.48 | 0.49 |
| Bugzilla | 0.64 | 0.48 | 0.56 | 0.56 | 0.54 | 0.55 | 0.56 | 0.60 | 0.61 | 0.62 | 0.61 | 0.64 | 0.62 | 0.63 | 0.61 | 0.58 | 0.53 | 0.54 | 0.57 | 0.63 | **0.65** | 0.44 | 0.45 | 0.44 | 0.51 | 0.49 | 0.52 |
| Columba | 0.65 | 0.53 | 0.63 | 0.63 | 0.62 | 0.62 | 0.63 | 0.62 | 0.64 | 0.62 | 0.62 | 0.64 | 0.65 | 0.62 | **0.69** | 0.61 | 0.63 | 0.65 | 0.55 | 0.62 | 0.68 | 0.47 | 0.47 | 0.53 | 0.56 | 0.55 | 0.57 |
| Postgres | 0.68 | 0.45 | 0.64 | 0.64 | 0.62 | 0.67 | 0.64 | 0.64 | 0.64 | 0.67 | 0.65 | 0.67 | 0.65 | 0.67 | **0.70** | 0.64 | 0.63 | 0.67 | 0.66 | **0.70** | 0.67 | 0.41 | 0.42 | 0.42 | 0.50 | 0.53 | 0.48 |
| Equinox | 0.61 | 0.46 | 0.55 | 0.54 | 0.53 | 0.55 | 0.54 | 0.57 | 0.60 | 0.57 | 0.57 | 0.60 | 0.61 | 0.57 | 0.62 | 0.60 | 0.58 | 0.52 | 0.57 | **0.63** | 0.61 | 0.44 | 0.46 | 0.45 | 0.53 | 0.55 | 0.51 |
| Jdt | 0.64 | 0.49 | 0.58 | 0.58 | 0.57 | 0.60 | 0.58 | 0.59 | 0.59 | 0.60 | 0.60 | 0.61 | 0.61 | 0.62 | 0.55 | 0.60 | 0.59 | 0.59 | 0.62 | 0.61 | **0.65** | 0.48 | 0.44 | 0.50 | 0.53 | 0.53 | 0.55 |
| Lucene | 0.66 | 0.50 | 0.61 | 0.60 | 0.59 | 0.62 | 0.61 | 0.62 | 0.63 | 0.61 | 0.66 | 0.62 | 0.67 | 0.65 | 0.61 | 0.62 | 0.61 | 0.64 | 0.63 | **0.68** | 0.64 | 0.49 | 0.52 | 0.47 | 0.56 | 0.59 | 0.54 |
| Mylyn | 0.63 | 0.51 | 0.59 | 0.59 | 0.58 | 0.58 | 0.59 | 0.60 | 0.62 | 0.62 | 0.60 | 0.64 | 0.62 | 0.61 | 0.56 | 0.62 | **0.65** | 0.55 | 0.64 | 0.61 | 0.64 | 0.49 | 0.47 | 0.51 | 0.58 | 0.55 | 0.60 |
| Pde | **0.67** | 0.51 | 0.62 | 0.61 | 0.60 | 0.63 | 0.61 | 0.63 | 0.63 | 0.63 | 0.65 | 0.64 | 0.65 | 0.66 | 0.66 | 0.61 | 0.63 | 0.63 | 0.66 | 0.59 | 0.66 | 0.54 | 0.45 | 0.51 | 0.59 | 0.51 | 0.61 |
| Ant-1.7 | 0.64 | 0.48 | 0.58 | 0.58 | 0.57 | 0.59 | 0.58 | 0.60 | 0.61 | 0.62 | 0.61 | 0.63 | 0.62 | 0.63 | 0.61 | 0.60 | 0.58 | 0.57 | 0.63 | 0.64 | **0.65** | 0.48 | 0.50 | 0.48 | 0.55 | 0.54 | 0.56 |
| Camel-1.6 | 0.57 | 0.47 | 0.54 | 0.54 | 0.53 | 0.53 | 0.54 | 0.55 | 0.55 | 0.57 | 0.55 | 0.57 | 0.55 | 0.57 | 0.57 | 0.57 | 0.54 | 0.57 | 0.56 | **0.58** | **0.58** | 0.45 | 0.45 | 0.47 | 0.47 | 0.49 | 0.49 |
| Jedit-4.3 | 0.53 | 0.42 | 0.50 | 0.49 | 0.48 | 0.49 | 0.49 | 0.51 | 0.51 | **0.54** | 0.51 | 0.53 | 0.51 | **0.54** | 0.48 | 0.51 | 0.52 | 0.49 | 0.49 | 0.51 | 0.52 | 0.40 | 0.36 | 0.38 | 0.50 | 0.48 | 0.47 |
| Prop-2 | **0.60** | 0.49 | 0.56 | 0.56 | 0.55 | 0.55 | 0.56 | 0.57 | 0.58 | 0.57 | 0.59 | 0.58 | **0.60** | 0.59 | 0.55 | 0.54 | 0.56 | 0.57 | 0.57 | 0.57 | 0.56 | 0.53 | 0.46 | 0.49 | 0.56 | 0.52 | 0.50 |
| Velocity-1.6 | 0.64 | 0.50 | 0.58 | 0.58 | 0.57 | 0.60 | 0.58 | 0.59 | 0.65 | 0.62 | 0.60 | **0.66** | 0.65 | 0.61 | 0.55 | 0.59 | 0.61 | 0.60 | 0.60 | 0.59 | 0.64 | 0.49 | 0.43 | 0.50 | 0.53 | 0.47 | 0.53 |
| Xalan-2.7 | 0.61 | 0.52 | 0.58 | 0.58 | 0.57 | 0.57 | 0.58 | 0.59 | 0.58 | 0.61 | 0.59 | 0.60 | 0.59 | 0.61 | 0.61 | 0.63 | 0.57 | **0.64** | 0.60 | 0.62 | 0.63 | 0.52 | 0.56 | 0.55 | 0.58 | 0.59 | 0.60 |
| Xerces-1.4 | **0.48** | 0.36 | 0.44 | 0.44 | 0.43 | 0.44 | 0.44 | 0.45 | 0.45 | 0.44 | **0.48** | 0.45 | **0.48** | 0.47 | 0.46 | 0.40 | 0.45 | 0.46 | 0.41 | **0.48** | 0.44 | 0.39 | 0.40 | 0.32 | 0.46 | 0.47 | 0.42 |
| **Average** | **0.66** | 0.56 | 0.62 | 0.62 | 0.60 | 0.62 | 0.62 | 0.63 | 0.64 | 0.64 | 0.64 | 0.65 | 0.65 | 0.65 | 0.63 | 0.63 | 0.63 | 0.63 | 0.63 | 0.65 | **0.66** | 0.54 | 0.54 | 0.54 | 0.59 | 0.58 | 0.59 |

### Reproducibility and Interpretation Notes

- **Primary implementation:** Original PARTH = complete project-aware reciprocal partial transport, alignment, hypergraph propagation, source-instance weighting, and **Gradient Boosting (GB)**. RF and LR are classifier substitution experiments only.
- **Experimental scope:** 24 target projects; 27 RQ2 configurations in total, including full PARTH, the seven original ablations, six additional intermediate weighting combinations, five representation controls, and eight additional classifier controls. The `w/o Weighting` configuration supplies the uniform-weight corner of the factorial design, and full PARTH supplies the three-factor corner.
- **Reported evidence:** The tables below present 24 target-specific means and the aggregate means for AUC, MCC, and G-Mean. The primary numerical source is `PARTH-RQ2-Revised-Results.xlsx`.
- **Run-level audit:** The summary workbook and this README excerpt do not independently document the 30 individual repetition records, solver feasibility diagnostics, standard deviations, or paired uncertainty intervals. Those should be retained with the execution manifest and run-level artifacts and verified before making reproducibility or statistical-significance claims.
- **Scope of inference:** Differences are descriptive aggregates unless accompanied by separately verified statistical analyses. Report project-level exceptions and avoid claiming that every ablation or classifier alternative loses on every target.

