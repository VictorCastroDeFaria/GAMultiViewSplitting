import random
import numpy as np
import os

import time

from hardnessFunctions import *
#from geneticFunctionsInteger import *
from fileUtilities import *

from mainOptimizationFunctions import *

from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier

import csv

from joblib import Parallel, delayed

###############################

import warnings
warnings.filterwarnings("ignore")

import argparse

from sklearn.cluster import KMeans


def trainingFolds(folder, filename, fold, fold_iteration, train_index_original, test_index, n_views):

    dataset_path = f"{folder}/{filename}"

    working_dataset_df, target_variable = processCsvToDataFrame(dataset_path)

    # Data extraction and specific parameters:
    n_genes = working_dataset_df.shape[1]
    n_instances = working_dataset_df.shape[0]

    n_classes = int(target_variable.nunique().values[0]) # Number of classes in the dataset
    # Using int() is necessary due to the non-serializable characteristic of the numpy.int64 variable type
    print("n_classes", n_classes)

    print("-----------")
    print("Fold:",fold)
    print("Fold Iteration:",fold_iteration)

    # Split data into Original Training and Test data:
    X_train_original = working_dataset_df.iloc[train_index_original]
    y_train_original = target_variable.iloc[train_index_original]

    X_test = working_dataset_df.iloc[test_index]
    y_test = target_variable.iloc[test_index]
    

    y_test_values = y_test.values.ravel()
    y_train_original_values = y_train_original.values.ravel()
  
    # Determining the random seed for the entire experiment (depends on the fold iteration)
    random.seed(fold_iteration) 

    print("------------------------")
    print('Fold:', fold, 'Fold Iteration:', fold_iteration)
        
    # Classification method of choice
    clf = KNeighborsClassifier(n_neighbors = 7)
        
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
    print("Single view accuracy: ",single_view_accuracy)
    print("Single View F1: ", single_view_f1)


    # Initializing random splits
    random_split = initializeIndividual(n_genes, n_views)

    # Make sure to assess the objective function with the original training data, along with the test data
    random_mean_accuracy = fitnessFunctionUnconstrained(random_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf)
    random_split_f1 = fitnessFunction(random_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf, performance_metric = "f1")

    print(f"Random Split Score (accuracy): ", round(random_mean_accuracy,2), " F1 Score: ", round(random_split_f1,2))

    # Transposition of tabular data - in this approach, the features will be the "points" to be clustered
    train_data_transposed = X_train_original_scaled.T

    # Obtaining the feature clusters, which will be the views
    kmeans_clusters = KMeans(n_clusters = n_views, random_state = fold_iteration, n_init="auto").fit(train_data_transposed)
    best_view_split = list(integerReorder(list(kmeans_clusters.labels_)))

    # Make sure to assess the objective function with the original training data, along with the test data
    optimized_mean_accuracy = fitnessFunctionUnconstrained(best_view_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf)
    optimized_split_f1 = fitnessFunction(random_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf, performance_metric = "f1")

    best_n_views = countViews(best_view_split)

    print("Mean Accuracies: (Optimized - AttrClust) ", optimized_mean_accuracy, " (Random) ",  random_mean_accuracy)
    print("Mean F1 Scores: (Optimized - AttrClust) ", optimized_split_f1, " (Random) ",  random_split_f1)

    # Writing the results to save later
    with open(csv_file_path,'a') as file:
        data_writer = csv.writer(file, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL,lineterminator = '\n')
        
        data_writer.writerow([folder,
                              filename,
                fold,
                fold_iteration,
                n_genes,
                n_views,
                best_n_views,
                n_instances,

                n_classes,

                single_view_accuracy,
                random_mean_accuracy,
                optimized_mean_accuracy,

                single_view_f1,
                random_split_f1,
                optimized_split_f1])


    json_data_entry = {

        "folder": folder,
        "file": filename,
        "fold": fold,
        "fold_iteration": fold_iteration,
        "n_genes": n_genes, # Number of genes (features)
        "n_views": n_views,
        "best_n_views": best_n_views,
        "n_instances": n_instances,
        'n_classes': n_classes, # Number of classes, since datasets are multiclass

        #----------------------------------------
        "best_view_split": best_view_split,
        "random_split": random_split,

        "train_index_original": train_index_original, # The original index for the training instances
        "test_index": test_index, # The original index for the test instances

        #------------------------------------------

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

# Creates the parser
parser = argparse.ArgumentParser(description="Argparse to receive arguments for the Attribute Clustering execution")

# Folder(s) where the datasets are stored:
parser.add_argument("--folder", type=str, help="Folder where the datasets are stored")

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

# Indexes for the instances to be used in the (original) training and test sets
parser.add_argument("--train_index_original", type=int, nargs="+", help="Original Training Set samples indexes")
parser.add_argument("--test_index", type=int, nargs="+", help="Test Set samples indexes")

# Extracting the arguments from the parser
args = parser.parse_args()

folder = args.folder
filename = args.filename
fold = args.fold
fold_iteration = args.fold_iteration
n_views = args.n_views
train_index_original = args.train_index_original
test_index = args.test_index


register_list = [[folder, filename, fold, fold_iteration, train_index_original, test_index, n_views]]

print("Folder:", folder, end = " ") 
time.sleep(0.2)
print("File:", filename, end = " ")
time.sleep(0.2)
print("Fold:", fold, end = " ")
time.sleep(0.2)
print("Fold Iteration: ", fold_iteration, end = " ")
time.sleep(0.2)
print("Number of Views:", n_views, end = " ")
time.sleep(0.2)

saving_folder = f"Results_attrClustering_Baseline_{n_views}_views"

checkFolder(saving_folder)

json_file_path = f"AttributeClustering_{n_views}_views.json"
csv_file_path = f'AttributeClustering_{n_views}_views.csv'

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

Parallel(n_jobs = 1)(delayed(trainingFolds)(folder, 
                                            filename,
                                                 fold,
                                                 fold_iteration,
                                                 train_index_original, 
                                                 test_index, 
                                                 n_views) for [folder, filename, fold, fold_iteration, train_index_original, test_index, n_views] in register_list)

#----------------------------------------------
