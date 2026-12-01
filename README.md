# GAMultiViewSplitting
This is the repository for the work described in ["Optimizing view generation in classification datasets" (FARIA et al., 2025)](https://ieeexplore.ieee.org/document/11228428), and part of the doctoral thesis "A Genetic Feature Set Partitioning Approach In Multi-View Learning With Dynamic View Selection". This set of codes optimizes Feature Set Partitioning (FSP) for a set of classification datasets, as to partition them into subsets of features to, then, be used for Multi-View Learning (MvL), both by majority voting and by Dynamic View Selection (DVS).

In summary, GAMVS is comprised of a Genetic Algorithm (GA) that optimizes the partition (organization) of feature sets into a given number of views (subsets), with the objective of obtaining the greatest performance for these views by MvL. To this end, we employed the DVS aggregation, so that each instance is classified only with the features from the view it is determined to be the easiest to classify. 

This classification difficulty is estimated by the _k-Disagreeing Neighbors_ measure, the percentage of neighboring instances (hereby set to 7) that belongs to a class different than that of the query instance. Since the class label of a test or validation instance is unavailable on the training step, this measure is estimated, either by the _entropy_based_ or the _mean-based kDN_ (further detailed in the references).

Therefore, this repository contains implementations of the FSP algorithms Attribute Clustering (AC), Optimal Feature Set Partitioning (OFSP), Genetic Algorithm for Multi-View Splitting (GAMVS) and Random-Based Partitioning. The latter doesn't need an specific implementation, it is embedded into every baseline's optimization codes.

The main objective is to obtain the accuracy and F1 score for every combination of baseline FSP algorithm and MvL aggregation, along with the single-view learning performance score (the learning step considering all features). In total, we explored 40 publicly available datasets, hereby alerady processed, in .csv format.

## Overview of Operations

The main order of operations in this repository is as follows:

1. Initiate the commands to optimize feature sets for a single baseline algorithm (wither AC, OFSP or GAMVS);
2. Execute the commands described in step 1, and obtain their results;
3. Segment the .json files for each baseline algorithm, and generate the learning commands;
4. Execute the learning commands obtained from step 3, and obtain their results.

## Setting the necessary libraries

First of all, create a virtual environment to install the necessary libraries in _requirements.txt_. Here, _venvname_ is whatever the name you choose for the virtual environment.

```cmd
python -m venv <venvname>
source venvname/bin/activate # Activates the virtual environment in Unix-based machines
```

If you're using a Windows OS, use this instead to activate the virtual environment:

```cmd
.\venv\Scripts\activate
```

Follwing the virtual environment activation, install the requirements:
```cmd
pip install -r requirements.txt
```

## Basic execution steps

The fundamental steps for each operation is as follows:

### 1. Generating the optimization commands

Select one of the baseline algorithms to partition the datasets' feature spaces (these sets are located in the folder _allSelectedCsvSets_). Then, on a command line terminal, execute one of the commands below:

* For OFSP:
```bash
python argparseGeneratorOFSP.py
```

* For AC:
```bash
python argparseGeneratorAC.py
```

* For GAMVS:
```bash
python argparseGeneratorScoreMetric.py
```

For each baseline, the output folders are as follows:

* AC: This is a clustering-based FSP method, so every detail is already embedded in the code;
```text
AC_OptimizationCommands/
├── 5_views
├── 10_views
└── 20_views
```
* OFSP: Two different settings, one for each score metric (F1 score or Accuracy) the OFSP optimizes towards;
```text
OFSP_OptimizationCommands/
├── metric_accuracy/
│   ├── 5_views
│   ├── 10_views
│   └── 20_views
├── metric_f1/
│   ├── 5_views
│   ├── 10_views
│   └── 20_views
```

* GAMVS: Four different settings, the total of the combinations of the score metrics (F1 and Accuracy) to optimize towards, and how the instance-based difficulty (mean-based or entropy-based) is estimated for instances outside of the training set.
```text
ScoreMetric_OptimizationCommands/
├── kDN_entropy_metric_accuracy/
│   ├── 5_views
│   ├── 10_views
│   └── 20_views
├── kDN_entropy_metric_f1/
│   ├── 5_views
│   ├── 10_views
│   └── 20_views
├── kDN_mean_metric_accuracy/
│   ├── 5_views
│   ├── 10_views
│   └── 20_views
├── kDN_mean_metric_f1/
│   ├── 5_views
│   ├── 10_views
│   └── 20_views
```

In each "__views_" subfolder there will be 10 _.txt_ files for each dataset. Each file contains 10 command line commands to be executed on the terminal, totaling 100 optimization experiments for each dataset. These commands won't be executed by a user's input, rather, they are meant to be executed by another python script.

### 2. Optimizing the view splits for each baseline

After generating the optimization commands, type one of the following commands:

* For OFSP:
```bash
python runJobsOFSP.py
```

* For AC:
```bash
python runJobsAC.py
```

* For GAMVS:
```bash
python runJobsScoreMetric.py
```

Each of these Python files will execute one command file at a time, and, by default, execute all 10 commands in each of these files, separately. The amount of optimizations to be executed simultaneously can be adjusted in each of these codes independently, according to one's hardware capabilities.

The optimization will take some time to conclude, so it's wise to execute it at a time the machine won't be needed.

The results will be saved on a newly-created folder with prefix _Results__. Each _.json_ file will contain the feature space splits for the random-based FSP and the baseline of choice, as well as some performance metrics associated with them (accuracy and F1 score with the DVS aggregation, including the single-view learning). 

However, the performance resulta are not drawn from these results files. Instead, they're obtained by generating another set of learning experiments from these results, further explained.

### 3. Generating the classification (learning) commands for the 

Each _.json_ file yielded from the optimizations must first be split individually for each separate experiment, and a command line code is generated to set up its corresponding learning experiment. Hence, you should input the following command, where <folder> is the folder in which the _.json_ results are stored.

```bash
python jsonDismemberment.py --folder <folder> 
```

This code creates a greater folder "_DISMEMBER_", and a subfolder "_DISMEMBER_{___}_" that contains the split files. The learning commands are also generated in a newly-created folder "_learningCommands_", and its subfolders come from each of the optimization results files.

The schematic below summarizes the folders generated by the _jsonDismemberment_ script: 

```text
DISMEMBER/
├── DISMEMBER_{___}/
learningCommands
├── {____}
```

Similar to the optimization commands .txt files, the learning files contain 10 commands each, and the code that runs the learning jobs can be adjusted to run less than 10 jobs at once.

### 4. Executing the learning experiments

Similarly to the optimization experiments, the learning experiments are executed all at once, by the following command:

```cmd
python runJobsLearning.py
```

For each different setting and number of views, a new folder with prefix "_LEARNING__" will be created and the results therein stored.

## Appendix A: The unconstrained algorithm

This work also contains the unconstrained GAMVS algorithm, which starts with 20 views (an arbitrarily high amount of views), but is allowed to lower this amount of views as the GA's solutions evolve. There are commands to make use of this setting, detailed below:

1. Generating the optimization commands:
```cmd
python argparseGeneratorUnconstrained.py
```

2. Executing the optimization:
```cmd
python runJobsUnconstrained.py
```

3. You generate and execute the learning commands the same way you do for the other baselines (check sections 3 and 4).


