import random
import numpy as np
import os

import time

from hardnessFunctions import *
from fileUtilities import *

from mainOptimizationFunctions import *

from sklearn.preprocessing import StandardScaler
from sklearn import svm

import csv

from joblib import Parallel, delayed

###############################

import warnings
warnings.filterwarnings("ignore")

import argparse

# Cria o parser
parser = argparse.ArgumentParser(description="Argparse to receive arguments for the AG execution")


def trainingFolds(folder, filename, fold, fold_iteration, train_index_original, test_index, n_views, performance_metric):

    
    dataset_path = f"{folder}/{filename}"
    working_dataset_df, target_variable = processCsvToDataFrame(dataset_path)

    # Data extraction and specific parameters:
    n_genes = working_dataset_df.shape[1]
    n_instances = working_dataset_df.shape[0]

    n_classes = int(target_variable.nunique().values[0]) # Number of classes in the dataset
    # Using int() is necessary due to the non-serializable characteristic of the numpy.int64 variable type
    print("n_classes", n_classes)

    print("-----------")
    print("Fold: ", fold, " Fold Iteration:", fold_iteration)

    # Split data into Original Training and Test data:
    X_train_original = working_dataset_df.iloc[train_index_original]
    y_train_original = target_variable.iloc[train_index_original]

    X_test = working_dataset_df.iloc[test_index]
    y_test = target_variable.iloc[test_index]
    

    y_test_values = y_test.values.ravel()
    y_train_original_values = y_train_original.values.ravel()
  
    # Determining the random seed for the entire experiment (depends on the fold iteration)
    random.seed(fold_iteration) 
        
    # Classification method of choice
    # For OFSP, the literature used SVM as base classifier, which can be a bit more expensive
    clf = svm.SVC(decision_function_shape='ovo')
        
    # Standard Scaling for Original Training and Testing data (must be a different scaler because the training data is different from the validation steps)
    scaler_train_original = StandardScaler()
    scaler_train_original.fit(X_train_original)
    X_train_original_scaled = pd.DataFrame(scaler_train_original.transform(X_train_original))
    X_test_scaled = pd.DataFrame(scaler_train_original.transform(X_test))
    y_test_values = y_test.values.ravel()

    # Single-view assessment
    single_view_model = clf.fit(X_train_original_scaled, y_train_original_values)
    single_view_accuracy = single_view_model.score(X_test_scaled,y_test_values)
    single_view_outputs = single_view_model.predict(X_test_scaled)
    single_view_f1 = f1_score(y_test_values, single_view_outputs, average='macro')
    print("Single View Accuracy: ", single_view_accuracy)
    print("Single View F1: ", single_view_f1)


    # Initializing random splits
    random_split = initializeIndividual(n_genes, n_views)
    
    # Make sure to assess the objective function with the original training data, along with the test data
    random_mean_accuracy = fitnessFunction(random_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf, performance_metric = "accuracy")
    # Make sure to assess the objective function with the original training data, along with the test data
    random_split_f1 = fitnessFunction(random_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf, performance_metric = "f1")

    print(f"Random Split Score (accuracy): ", round(random_mean_accuracy,2), " F1 Score: ", round(random_split_f1,2))

    # There must be a different random state each time the GA is initialized, to be used in the Stratified Shuffle Split (Validation data reshuffling)
    random_shuffle_state = random.randint(1,100)
    print("Random Shuffle State", random_shuffle_state)


    # best_individual, best_score, mean_scores, max_scores, std_scores, population, mean_rand_scores, std_rand_scores, amount_unfeasible

    # Initializing optimized view splits - Via Optimal Feature Set Partition
    time1 = time.time()
    best_view_split = optimalFeatureSetPartitioning(n_views,
                    X_train_original,
                    y_train_original,
                    classifier = clf,
                    random_shuffle_state = random_shuffle_state,
                    performance_metric=performance_metric)
    
    best_n_views = countViews(best_view_split)
    time2 = time.time()
    # Clear the line and print the bar
    print("Elapsed time: ", seconds_to_hms(time2 - time1), flush=True)

    # Make sure to assess the objective function with the original training data, along with the test data
    optimized_mean_accuracy = fitnessFunction(best_view_split, best_n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf, performance_metric = "accuracy")
    optimized_split_f1 = fitnessFunction(random_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf, performance_metric = "f1")

    print("Mean Accuracies: (Optimized) ", optimized_mean_accuracy, " (Random) ",  random_mean_accuracy)

    # Writing the results to save later
    with open(csv_file_path,'a') as file:
        data_writer = csv.writer(file, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL,lineterminator = '\n')
        
        data_writer.writerow([folder,
                              filename,
                  fold,
                  fold_iteration,
                  n_genes,
                  n_views,
                  n_instances,
   
                  single_view_accuracy,
                  random_mean_accuracy,
                  optimized_mean_accuracy,
                  
                  
                single_view_f1,
                  random_split_f1,
                  optimized_split_f1])



    # Saving data to .json file step

    #json_file_path = f"{folder}_{filename}_results.json"

    json_data_entry = {

        "folder": folder,
        "dataset": filename,
        "fold": fold,
        "fold_iteration": fold_iteration,
        "n_genes": n_genes, # Number of genes (features)
        "n_views": n_views,
        "n_instances": n_instances,
        'n_classes': n_classes, # Number of classes, since datasets are multiclass

        #----------------------------------------

        "best_view_split": best_view_split, # Via OFSP
        "random_split": random_split,

        "train_index_original": train_index_original, # The original index for the training instances
        "test_index": test_index, # The original index for the test instances

        #------------------------------------------

        # Accuracy Scores
        "single_view_accuracy": single_view_accuracy,
        "random_mean_accuracy": random_mean_accuracy, # Via Dynamic View Selection
        "optimized_mean_accuracy": optimized_mean_accuracy, # Via Dynamic View Selection

        # F1 Scores
	    "single_view_f1": single_view_f1,
        "random_split_f1": random_split_f1, # Via Dynamic View Selection
        "optimized_split_f1": optimized_split_f1 # Via Dynamic View Selection

        #----------------------------------------

    }

    saveExperimentResults(json_data_entry, file_path=json_file_path)

# Folder(s) where the datasets are stored:
parser.add_argument("--folder", type=str, help="Folder where the dataset is stored")

# Dataset's filename:
parser.add_argument("--filename", type=str, help="Dataset's filename")

# Fold number
parser.add_argument("--fold", type=int, help="Fold number")

# Fold Iteration number
parser.add_argument("--fold_iteration", type=int, help="Fold Iteration number")

# Random State seting
random_state = 15

# Number of Views for the Multi-View Learning
parser.add_argument("--n_views", type=int, help="Number of Views for the Multi-View Learning") 

# How the GA assess classification performance
parser.add_argument("--performance_metric", type=str, help="Accuracy or F1, assessing classification performance")

# Índices dos exemplos de treinamento (original, que vão virar treino e validação) e teste
parser.add_argument("--train_index_original", type=int, nargs="+", help="Original Training Set samples indexes")
parser.add_argument("--test_index", type=int, nargs="+", help="Test Set samples indexes")

# Faz o parsing dos argumentos
args = parser.parse_args()

# Passagem dos argumentos para variáveis

folder = args.folder
filename = args.filename
fold = args.fold
fold_iteration = args.fold_iteration
n_views = args.n_views
train_index_original = args.train_index_original
test_index = args.test_index
performance_metric = args.performance_metric


register_list = [[folder, filename, fold, fold_iteration, train_index_original, test_index, n_views]]

print("Folder:", folder) 
time.sleep(0.2)
print("File:", filename)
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

print("performance_metric", performance_metric)
time.sleep(0.2)

saving_folder = f"Results_OFSP_Baseline_{n_views}_views_{performance_metric}"

checkFolder(saving_folder)

json_file_path = f"{saving_folder}/OFSP_Baseline_{performance_metric}_{n_views}_views.json"
csv_file_path = f"{saving_folder}/OFSP_Baseline_{performance_metric}_{n_views}_views.csv"

#----------------------------------------------

if not os.path.exists(csv_file_path):
    with open(csv_file_path,'a') as file:
        data_writer = csv.writer(file, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL,lineterminator = '\n')
    
        data_writer.writerow(["folder",
                              "filename",
                                "fold",
                                "fold_iteration",
                                "n_genes",
                                "n_views",
                               "n_instances",

                                "single_view_accuracy",
                                "random_mean_accuracy",
                                "optimized_mean_accuracy",
                                
                                "single_view_f1",
                                "random_split_f1",
                                "optimized_split_f1"

                                ])
#----------------------------------------------
#----------------------------------------------

Parallel(n_jobs = 1)(delayed(trainingFolds)(folder, 
                                            filename,
                                                 fold,
                                                 fold_iteration,
                                                 train_index_original, 
                                                 test_index, 
                                                 n_views,
                                                 performance_metric) for [folder, filename, fold, fold_iteration, train_index_original, test_index, n_views] in register_list)

#----------------------------------------------

#for folder in folders:
#    
#    files = os.listdir(folder)
#
#    print("Exploring folder", folder)
#
#    print(files)
#
#    datasets_names = [extractFilenameCore(filename) for filename in files]
#
#    for task_id in study.tasks:
#
#        task = openml.tasks.get_task(task_id)
#        
#        dataset = openml.datasets.get_dataset(task.dataset_id)
#    
#        if dataset.name in datasets_names:
#        
#            each_file = appendFilenameCore(dataset.name)
#            filename = f'{folder}/{each_file}'
#
#            # Para cada view
#            for n_views in n_views_possbilities:
#    
#                for fold in range(10):
#                
#                    train_index_original, test_index = task.get_train_test_split_indices(fold = fold)
#
#                    print(fold, dataset.name,"Train splits:", train_index_original[:5],"Test splits:", test_index[:5])
#                    for fold_iteration in range(10):
#                        register_list.append([filename, fold, fold_iteration, train_index_original, test_index, n_views])
#
    