import random
import os

import time

from hardnessFunctions import *
from fileUtilities import *

from mainOptimizationFunctions import *
from learningFunctions import *

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

import csv

###############################

import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn import svm
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, accuracy_score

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

print("Number of Views:", n_views)
time.sleep(0.2)
print("Training data indexes (First 5 ones):", train_index_original[:5])
time.sleep(0.2)
print("Test data indexes (First 5 ones):", test_index[:5])
time.sleep(0.2)
print("random_split:", random_split[:5])
time.sleep(0.2)
print("optimized_split:", best_view_split[:5])
time.sleep(0.2)


dataset_path = f"{folder}/{dataset}"
working_dataset_df, target_variable = processCsvToDataFrame(dataset_path)

# Data extraction and specific parameters:
n_genes = working_dataset_df.shape[1]
n_instances = working_dataset_df.shape[0]

print("-----------")
print("Fold:",fold)
print("Fold:",fold_iteration)

# This variable used to be called "GAMVS_split", but had its name changed since it received optimized splits from other FSP methods
optimized_split = best_view_split

# Random split n_views
n_views_random = countViews(random_split)

# Opt split n_views
n_views_optimized = countViews(optimized_split)

random_splits_decoded = solutionDecoder(random_split, n_views_random)
optimized_split_decoded = solutionDecoder(optimized_split, n_views_optimized)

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
clf_svm = svm.SVC(decision_function_shape='ovo') # Support Vector Machines
clf_rf = RandomForestClassifier(criterion='entropy', random_state=fold_iteration) # Random Forest Classifiers
clf_xgb = XGBClassifier(
    objective="binary:logistic",
    tree_method="hist",
    device="cuda",
    enable_categorical=True,
    random_state=fold_iteration,
    n_jobs=1
)# XGBoost
clf_gnb = GaussianNB() 

classifiers = [clf_knn, clf_svm, clf_rf, clf_xgb, clf_gnb]
classifier_names = ["kNN", "SVM", "RFC", "XGB", "NB"]

learning_steps = [#Single_view Accuracy
                "single_view_acc",
                  "single_view_f1",

                  # Random Maj Voting
                  "random_acc_maj_voting",
                  "random_f1_maj_voting",

                  # Random DVS
                  "random_DVS_accuracy_mean",
                  "random_DVS_f1_mean",
                  "random_DVS_accuracy_entropy",
                  "random_DVS_f1_entropy",

                  # GAMVS Maj Voting - GAMVS deveria ser Optimized
                  "optimized_acc_maj_voting",
                  "optimized_f1_maj_voting",

                  # GAMVS DVS
                  "optimized_DVS_accuracy_mean",
                  "optimized_DVS_f1_mean",
                  "optimized_DVS_accuracy_entropy",
                  "optimized_DVS_f1_entropy"]

clf_and_steps = []

for name in classifier_names:
    for step in learning_steps:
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
csv_file_path = f"{destination_folder}/{destination_folder}.csv"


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

    # Random Split - Make sure to assess the objective function with the original training data, along with the test data
    # Majority Voting Scheme

    # The "Complete" Fitness Functions compute all 4 possible combinations of score (F1 and Accuracy) with kDN estimation (Entropy or Mean)
    random_acc_maj_voting, random_f1_maj_voting = majorityVoteAggregationComplete(X_train_original_scaled, X_test_scaled, y_train_original, y_test, random_splits_decoded, clf)

    # (Dynamic View Selection) - Based on instance-level classification difficulty
    random_DVS_accuracy_mean, random_DVS_f1_mean, random_DVS_accuracy_entropy, random_DVS_f1_entropy = fitnessFunctionUnconstrainedComplete(random_split, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf)


    # Optimized Split (GAMVS) - Make sure to assess the objective function with the original training data, along with the test data
    # Majority Voting Scheme

    # The "Complete" Fitness Functions compute all 4 possible combinations of score (F1 and Accuracy) with kDN estimation (Entropy or Mean)
    optimized_acc_maj_voting, optimized_f1_maj_voting = majorityVoteAggregationComplete(X_train_original, X_test, y_train_original, y_test, optimized_split_decoded, clf)

    # (Dynamic View Selection) - Based on instance-level classification difficulty
    optimized_DVS_accuracy_mean, optimized_DVS_f1_mean, optimized_DVS_accuracy_entropy, optimized_DVS_f1_entropy = fitnessFunctionUnconstrainedComplete(optimized_split, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf)

    time2 = time.time()

    print("Using technique ", clf_name, ": ", seconds_to_hms(time2 - time1))
    print("---------------------")

    learning_results = [#Single_view Accuracy
                single_view_acc,
                single_view_f1,

                # Random Maj Voting
                random_acc_maj_voting,
                random_f1_maj_voting,

                # Random DVS
                random_DVS_accuracy_mean,
                random_DVS_f1_mean,
                random_DVS_accuracy_entropy,
                random_DVS_f1_entropy,

                # GAMVS Maj Voting
                optimized_acc_maj_voting,
                optimized_f1_maj_voting,

                # GAMVS DVS
                optimized_DVS_accuracy_mean,
                optimized_DVS_f1_mean,
                optimized_DVS_accuracy_entropy,
                optimized_DVS_f1_entropy]

    learning_results_all = learning_results_all + learning_results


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
json_file_path = f"{destination_folder}/{destination_folder}.json"

json_data_entry = {key: value for key, value in zip(csv_columns_list, csv_results_list)}


saveExperimentResults(json_data_entry, file_path = json_file_path)
