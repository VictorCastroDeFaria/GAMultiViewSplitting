import random
import numpy as np
import os

import time

from hardnessFunctions import *
#from geneticFunctionsInteger import *
from fileUtilities import *

from geneticFunctionsInteger4 import *
from learningFunctions import *

#from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
#from sklearn.model_selection import train_test_split
#from sklearn.ensemble import RandomForestClassifier
#from scipy.stats import wilcoxon
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

import csv

#from joblib import Parallel, delayed

###############################

import warnings
warnings.filterwarnings("ignore")


from sklearn.ensemble import RandomForestClassifier
from sklearn import svm
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, accuracy_score
#from tabpfn import TabPFNClassifier
from sklearn.naive_bayes import GaussianNB


import argparse

# Cria o parser
parser = argparse.ArgumentParser(description="Argparse to receive arguments for the learning steps execution")


# Parâmetros de entrada do Argparse:
# 1. Dataset (folder)
# 1. Dataset (file)
# 2. Número do fold
# 3. Número do fold iteration 
# 4. Fold de treinamento
# 5. Fold de teste 
# 6. Split aleatório
# 7. Split obtido por GAMVS
# 8. Split obtido por OFSP (depois)
# 9. n_views (talvez)

alpha = 0.5 

# Random State setting
random_state = 15


# Folder(s) where the datasets are stored:
parser.add_argument("--source_folder", type=str, help="Folder where the dataset is stored")

# File to which extract the information:
parser.add_argument("--source_file", type=str, help="Dataset's filename")

# Folder to store the learning results
parser.add_argument("--destination_folder", type=str, help="Folder to store the learning results")

# Faz o parsing dos argumentos
args = parser.parse_args()

# Passagem dos argumentos para variáveis

source_folder = args.source_folder
source_file = args.source_file
destination_folder = args.destination_folder

destination_folder = f"{destination_folder}"

json_file_path = f"{source_folder}/{source_file}"

experiment_keys = ['folder', 'dataset', 'fold', 'fold_iteration', 'n_classes', 'n_views', 'best_view_split', 'random_split', 'train_index_original', 'test_index']

with open(json_file_path, 'r') as file:
   data_list = json.load(file)

json_file_entry = data_list[0]
folder = json_file_entry["folder"]
dataset = json_file_entry["dataset"]
fold = json_file_entry["fold"]
fold_iteration = json_file_entry["fold_iteration"]
n_classes = json_file_entry["n_classes"]
n_views = json_file_entry["n_views"]
best_view_split = json_file_entry["best_view_split"]
random_split = json_file_entry["random_split"]
train_index_original = json_file_entry["train_index_original"]
test_index = json_file_entry["test_index"]


print("Folder:", folder) 
time.sleep(0.2)
print("File:", dataset)
time.sleep(0.2)
print("Fold:", fold)
time.sleep(0.2)
print("Fold Iteration: ", fold_iteration)
time.sleep(0.2)

print("Alpha:", alpha)
time.sleep(0.2)
print("Number of Views:", n_views)
time.sleep(0.2)
print("Training data indexes (First 5 ones):", train_index_original[:5])
time.sleep(0.2)
print("Test data indexes (First 5 ones):", test_index[:5])
time.sleep(0.2)
print("random_split:", random_split[:5])
time.sleep(0.2)
print("GAMVS_split:", best_view_split[:5])
time.sleep(0.2)


dataset_path = f"{folder}/{dataset}"
working_dataset_df, target_variable = processCsvToDataFrame(dataset_path)

# Data extraction and specific parameters:
n_genes = working_dataset_df.shape[1]
n_instances = working_dataset_df.shape[0]

print("-----------")
print("Fold:",fold)
print("Fold:",fold_iteration)


# Random split n_views

# Opt split n_views

GAMVS_split = best_view_split

# Determinar o número de views de cada split
n_views_random = countViews(random_split)
n_views_optimized = countViews(GAMVS_split)

random_splits_decoded = solutionDecoder(random_split, n_views_random)
GAMVS_split_decoded = solutionDecoder(GAMVS_split, n_views_optimized)

# X Train

X_train_original = working_dataset_df.iloc[train_index_original]

# Y train
y_train_original = target_variable.iloc[train_index_original]

# X test
X_test = working_dataset_df.iloc[test_index]

# Y test
y_test = target_variable.iloc[test_index]

y_test_values = y_test.values.ravel()
y_train_original_values = y_train_original.values.ravel()

# Determining the random seed for the entire experiment (depends on the fold iteration)
random.seed(fold_iteration)

print("------------------------")
print('Fold:', fold, 'Fold Iteration:', fold_iteration)


# Standard Scaling for Original Training and Testing data (must be a different scaler because the training data is different from the validation steps)
scaler_train_original = StandardScaler()
scaler_train_original.fit(X_train_original)
X_train_original_scaled = pd.DataFrame(scaler_train_original.transform(X_train_original))
X_test_scaled = pd.DataFrame(scaler_train_original.transform(X_test))
y_test_values = y_test.values.ravel()


# Classification methods of choice
clf_knn = KNeighborsClassifier(n_neighbors = 7) # K-nearest Neighbors
#clf_svm = svm.SVC(decision_function_shape='ovo') # Support Vector Machines
#clf_rf = RandomForestClassifier(criterion='entropy', random_state=fold_iteration) # Random Forest Classifiers
#clf_xgb = XGBClassifier(
#    objective="binary:logistic",
#    tree_method="hist",
#    device="cuda",
#    enable_categorical=True,
#    random_state=fold_iteration,
#    n_jobs=1
#)# XGBoost
#clf_tabpfn = TabPFNClassifier() # tabPFN Classifier
clf_gnb = GaussianNB() 

#classifiers = [clf_knn, clf_svm, clf_rf, clf_tabpfn, clf_xgb]
#classifier_names = ["kNN", "SVM", "RFC", "tabPFN", "XGB"]

#classifiers = [clf_knn, clf_svm, clf_rf, clf_xgb, clf_gnb]
#classifier_names = ["kNN", "SVM", "RFC", "XGB", "NB"]

classifiers = [clf_knn, clf_gnb]
classifier_names = ["kNN", "NB"]

# Meta-classifier for the Stacked Aggregation step - Logistic Regression
meta_classifier = LogisticRegression(random_state=fold_iteration)

learning_steps = [#Single_view Accuracy
                "single_view_acc",
                  "single_view_f1",

                  # Random Maj Voting
                  #"random_acc_maj_voting",
                  #"random_f1_maj_voting",
                  # Random Stacked
                  "random_acc_stacked",
                  "random_f1_stacked",
                  # Random DVS
                  #"random_DVS_accuracy_mean",
                  #"random_DVS_f1_mean",
                  #"random_DVS_accuracy_entropy",
                  #"random_DVS_f1_entropy",

                  # GAMVS Maj Voting - GAMVS deveria ser Optimized
                  #"GAMVS_acc_maj_voting",
                  #"GAMVS_f1_maj_voting",
                  # GAMVS Stacked 
                  "GAMVS_acc_stacked",
                  "GAMVS_f1_stacked",
                  # GAMVS DVS
                  #"GAMVS_DVS_accuracy_mean",
                  #"GAMVS_DVS_f1_mean",
                  #"GAMVS_DVS_accuracy_entropy",
                  #"GAMVS_DVS_f1_entropy"
                  ]

clf_and_steps = []

for name in classifier_names:
    for step in learning_steps:
        #print(len(learning_steps))
        #print(f"{name}_{step}")
        clf_and_steps.append(f"{name}_{step}")

standard_csv_columns = ["folder",
                        "dataset",
                        "fold",
                        "fold_iteration",
                        "n_views",
                        "best_n_views"]

csv_columns_list = standard_csv_columns + clf_and_steps

#saving_folder = f"Learning_Integer_{n_views_random}_views"
checkFolder(destination_folder)
csv_file_path = f"{destination_folder}/{destination_folder}_STACK.csv"


if not os.path.exists(csv_file_path):
    with open(csv_file_path,'a') as file:
        data_writer = csv.writer(file, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL,lineterminator = '\n')

        data_writer.writerow(csv_columns_list)


learning_results_all  = [] 

# For each classifier:

for clf, clf_name in zip(classifiers, classifier_names):

    #print("Using technique: ", clf_name)

    time1 = time.time()
    # Single-View Accuracy

    single_view_model = clf.fit(X_train_original_scaled, y_train_original_values)
    single_view_acc = single_view_model.score(X_test_scaled,y_test_values)
    single_view_outputs = clf.predict(X_test_scaled)
    single_view_f1 = f1_score(y_test_values, single_view_outputs, average='macro')

    #print("Single view accuracy: ", single_view_acc)
    #print("Single view F1: ", single_view_f1)

    # Random Split

    # Make sure to assess the objective function with the original training data, along with the test data

    #random_split_oldOF = oldFitnessFunction(random_split, n_views_random, X_train_original_scaled, y_train_original, alpha)

    # Voto Majoritário

    #random_acc_maj_voting, random_f1_maj_voting = majorityVoteAggregationComplete(X_train_original_scaled, X_test_scaled, y_train_original, y_test, random_splits_decoded, clf)
    #print("random_acc_maj_voting", random_acc_maj_voting)
    #print("random_f1_maj_voting", random_f1_maj_voting)

    # Agregação em pilha (Stacked) - meta classifier (Logistic Regression)

    random_acc_stacked, random_f1_stacked = stackedAggregationComplete(X_train_original_scaled, X_test_scaled, y_train_original, y_test, random_splits_decoded, clf, meta_classifier)
    #print("random_acc_stacked", random_acc_stacked)
    #print("random_f1_stacked", random_f1_stacked)

    # (Dynamic View Selection) - Baseado em dificuldade a nível de instância

    #random_DVS_accuracy_mean, random_DVS_f1_mean, random_DVS_accuracy_entropy, random_DVS_f1_entropy = fitnessFunctionUnconstrainedComplete(random_split, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf)
    #print("random_DVS_accuracy_mean", random_DVS_accuracy_mean)
    #print("random_DVS_f1_mean", random_DVS_f1_mean)
    #print("random_DVS_accuracy_entropy", random_DVS_accuracy_entropy)
    #print("random_DVS_f1_entropy", random_DVS_f1_entropy)

    # Votação ponderada (talvez)

    # Optimized Split (GAMVS)

    # Make sure to assess the objective function with the original training data, along with the test data
    #optimized_split_oldOF = oldFitnessFunction(GAMVS_split, n_views_optimized, X_train_original_scaled, y_train_original, alpha)
    #print("random_mean_accuracy", random_mean_accuracy)

    # Voto Majoritário
    #GAMVS_acc_maj_voting, GAMVS_f1_maj_voting = majorityVoteAggregationComplete(X_train_original, X_test, y_train_original, y_test, GAMVS_split_decoded, clf)
    #print("GAMVS_acc_maj_voting", GAMVS_acc_maj_voting)
    #print("GAMVS_f1_maj_voting", GAMVS_f1_maj_voting)

    # Agregação em pilha (Stacked)

    GAMVS_acc_stacked, GAMVS_f1_stacked = stackedAggregationComplete(X_train_original, X_test, y_train_original, y_test, GAMVS_split_decoded, clf, meta_classifier)
    #print("GAMVS_acc_stacked", GAMVS_acc_stacked)
    #print("GAMVS_f1_stacked", GAMVS_f1_stacked)

    # (Dynamic View Selection) - Baseado em dificuldade a nível de instância
    #GAMVS_DVS_accuracy_mean, GAMVS_DVS_f1_mean, GAMVS_DVS_accuracy_entropy, GAMVS_DVS_f1_entropy = fitnessFunctionUnconstrainedComplete(GAMVS_split, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf)
    #print("GAMVS_DVS_accuracy_mean", GAMVS_DVS_accuracy_mean)
    #print("GAMVS_DVS_f1_mean", GAMVS_DVS_f1_mean)
    #print("GAMVS_DVS_accuracy_entropy", GAMVS_DVS_accuracy_entropy)
    #print("GAMVS_DVS_f1_entropy", GAMVS_DVS_f1_entropy)


    time2 = time.time()
    print("Using technique ", clf_name, ": ", seconds_to_hms(time2 - time1))
    print("---------------------")
        # Votação ponderada (talvez)

    #print("Accuracies (DVS - Mean): (Optimized) ", GAMVS_DVS_accuracy_mean, " (Random) ",  random_DVS_accuracy_mean)
    #print("F1 Scores (DVS - Mean): (Optimized) ", GAMVS_DVS_f1_mean, " (Random) ",  random_DVS_f1_mean)
    #print("Accuracies (DVS - Entropy): (Optimized) ", GAMVS_DVS_accuracy_entropy, " (Random) ",  random_DVS_accuracy_entropy)
    #print("F1 Scores (DVS - Entropy): (Optimized) ", GAMVS_DVS_f1_entropy, " (Random) ",  random_DVS_f1_entropy)
    #print("---------------------")

    learning_results = [#Single_view Accuracy
                single_view_acc,
                single_view_f1,

                # Random Maj Voting
                #random_acc_maj_voting,
                #random_f1_maj_voting,
                # Random Stacked
                random_acc_stacked,
                random_f1_stacked,
                # Random DVS
                #random_DVS_accuracy_mean,
                #random_DVS_f1_mean,
                #random_DVS_accuracy_entropy,
                #random_DVS_f1_entropy,

                # GAMVS Maj Voting
                #GAMVS_acc_maj_voting,
                #GAMVS_f1_maj_voting,
                # GAMVS Stacked 
                GAMVS_acc_stacked,
                GAMVS_f1_stacked,
                # GAMVS DVS
                #GAMVS_DVS_accuracy_mean,
                #GAMVS_DVS_f1_mean,
                #GAMVS_DVS_accuracy_entropy,
                #GAMVS_DVS_f1_entropy
                ]

    learning_results_all = learning_results_all + learning_results

    #print(len(learning_results_all))

first_columns = [folder,
                dataset,
                fold,
                fold_iteration,
                n_views_random,
                n_views_optimized]

csv_results_list = first_columns + learning_results_all


# Writing the results to save later
with open(csv_file_path,'a') as file:
    data_writer = csv.writer(file, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL, lineterminator = '\n')
        
    data_writer.writerow(csv_results_list)

    #----------------------------------------------


#f"{saving_folder}/Learning_{n_views_random}_views.csv"
json_file_path = f"{destination_folder}/{destination_folder}_STACK.json"

json_data_entry = {key: value for key, value in zip(csv_columns_list, csv_results_list)}

#print(json_data_entry)

saveExperimentResults(json_data_entry, file_path = json_file_path)
