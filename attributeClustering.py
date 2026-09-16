import random
import numpy as np
import os

import time

from hardnessFunctions import *
#from geneticFunctionsInteger import *
from fileUtilities import *

from geneticFunctionsInteger3 import *


from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from scipy.stats import wilcoxon
from sklearn.neighbors import KNeighborsClassifier

import csv

from joblib import Parallel, delayed

###############################

import warnings
warnings.filterwarnings("ignore")

import argparse

from sklearn.cluster import KMeans

# Cria o parser
parser = argparse.ArgumentParser(description="Argparse to receive arguments for the AG execution")

#(folder, 
#filename,
#fold,
#fold_iteration,
#train_index_original, 
#test_index, 
#n_views)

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
    print("Single view accuracy: ",single_view_accuracy)


    # Initializing random splits
    random_split = initializeIndividual(n_genes, n_views)

    # Make sure to assess the objective function with the original training data, along with the test data
    random_mean_accuracy = fitnessFunction2(random_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf)
    random_split_oldOF = oldFitnessFunction2(random_split, n_views, X_train_original_scaled, y_train_original, alpha)

    print("Random Split Score (accuracy): ", random_mean_accuracy)

    # best_individual, best_score, mean_scores, max_scores, std_scores, population, mean_rand_scores, std_rand_scores, amount_unfeasible

    # Transposition of tabular data - in this approach, the features will be the "points" to be clustered
    train_data_transposed = X_train_original_scaled.T

    # Obtaining the feature clusters, which will be the views
    kmeans_clusters = KMeans(n_clusters = n_views, random_state = fold_iteration, n_init="auto").fit(train_data_transposed)
    best_view_split = list(integerReorder(list(kmeans_clusters.labels_)))

    # Make sure to assess the objective function with the original training data, along with the test data
    optimized_split_oldOF = oldFitnessFunction2(best_view_split, n_views, X_train_original_scaled, y_train_original, alpha)
    optimized_mean_accuracy = fitnessFunction2(best_view_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf)

    best_n_views = countViews(best_view_split)
    #print(random_split[10:30])
    #print(best_view_split[10:30])


    print("Mean Accuracies: (Optimized - AttrClust) ", optimized_mean_accuracy, " (Random) ",  random_mean_accuracy)

    random_minKDN_train = minimumTrainKDN(random_split, n_views, X_train_original_scaled, y_train_original)
    opt_minKDN_train = minimumTrainKDN(best_view_split, best_n_views, X_train_original_scaled, y_train_original)
        
    # Calculate how many instances are easier in the easiest view of the optmimized split
    # rather than in the easiest view of the random split (Train set)
    opt_easier_train = calculateSurpassing(random_minKDN_train, opt_minKDN_train)
        
    random_minKDN_test = minimumTestKDN(random_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf)
    opt_minKDN_test = minimumTestKDN(best_view_split, best_n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf)
                
    # Calculate how many instances are easier in the easiest view of the optmimized split
    # rather than in the easiest view of the random split (Test set, estimated kDN)
    opt_easier_test = calculateSurpassing(random_minKDN_test, opt_minKDN_test)

    mean_kdn_random_train = np.mean(random_minKDN_train)
    mean_kdn_opt_train = np.mean(opt_minKDN_train)

    mean_kdn_random_test = np.mean(random_minKDN_test)
    mean_kdn_opt_test = np.mean(opt_minKDN_test)


    # Writing the results to save later
    with open(csv_file_path,'a') as file:
        data_writer = csv.writer(file, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL,lineterminator = '\n')
        
        data_writer.writerow([folder,
                              filename,
                  fold,
                  fold_iteration,
                  alpha,
                  n_genes,
                  n_views,
                  best_n_views,
                  n_instances,

                  n_classes,

                  single_view_accuracy,
                  random_mean_accuracy,
                  optimized_mean_accuracy,
                  random_split_oldOF,
                  optimized_split_oldOF,
                  mean_kdn_random_train,
                mean_kdn_opt_train,
                opt_easier_train,
                mean_kdn_random_test,
                mean_kdn_opt_test,
                opt_easier_test])



    # Saving data to .josn file step

    #json_file_path = f"{folder}_{filename}_results.json"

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
        'alpha': alpha, # Instance-based difficulty measure threshold - for purposes other than optimization


        #----------------------------------------
        "best_view_split": best_view_split,
        "random_split": random_split,

        "train_index_original": train_index_original, # The original index for the training instances
        "test_index": test_index, # The original index for the test instances

        #------------------------------------------

        "single_view_accuracy": single_view_accuracy,
        "random_mean_accuracy": random_mean_accuracy, # Via Dynamic View Selection
        "optimized_mean_accuracy": optimized_mean_accuracy, # Via Dynamic View Selection
        "random_split_oldOF": random_split_oldOF,
        "optimized_split_oldOF": optimized_split_oldOF,

        "mean_kdn_random_train": mean_kdn_random_train,
        "mean_kdn_opt_train": mean_kdn_opt_train,

            # Calculate how many instances are easier in the easiest view of the optmimized split
            # rather than in the easiest view of the random split (Test set)
        "opt_easier_train": opt_easier_train,

        "mean_kdn_random_test": mean_kdn_random_test,
        "mean_kdn_opt_test": mean_kdn_opt_test,

            # Calculate how many instances are easier in the easiest view of the optmimized split
            # rather than in the easiest view of the random split (Test set)
        "opt_easier_test": opt_easier_test,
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


#prob_mutation = 0.05
#prob_crossover = 0.50


# Instance Hardness Threshold
parser.add_argument("--alpha", type=float, help="Instance Hardness Threshold")
#alpha = 0.5 

# Random State seting
random_state = 15

## Initialize the random state
#random.seed(random_state)

## Amount of iterations through which each fold will be executed
#fold_iterations = 10

# Number of Views for the Multi-View Learning
parser.add_argument("--n_views", type=int, help="Number of Views for the Multi-View Learning") 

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

alpha = args.alpha
n_views = args.n_views

train_index_original = args.train_index_original
test_index = args.test_index

print("Alpha: ", alpha)

register_list = [[folder, filename, fold, fold_iteration, train_index_original, test_index, n_views]]

print("Folder:", folder, end = " ") 
time.sleep(0.2)
print("File:", filename, end = " ")
time.sleep(0.2)
print("Fold:", fold, end = " ")
time.sleep(0.2)
print("Fold Iteration: ", fold_iteration, end = " ")
time.sleep(0.2)
print("Alpha:", alpha, end = " ")
time.sleep(0.2)
print("Number of Views:", n_views, end = " ")
time.sleep(0.2)
#print("Training data indexes (First 5 ones):", train_index_original[:5])
#time.sleep(0.2)
#print("Test data indexes (First 5 ones):", test_index[:5])
#time.sleep(0.2)

json_file_path = f"AttributeClustering_{n_views}_views.json"
csv_file_path = f'AttributeClustering_{n_views}_views.csv'

#first_gen_mutation = 0.5


#register_list.append([folder, filename, fold, fold_iteration, train_index_original, test_index, n_views])

#----------------------------------------------

#def checkFile(file_name):
#    if not os.path.exists(file_name):
#        os.makedirs(file_name)
if not os.path.exists(csv_file_path):
    with open(csv_file_path,'a') as file:
        data_writer = csv.writer(file, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL,lineterminator = '\n')
    
        data_writer.writerow(["folder",
                              "file",
                                  "fold",
                                  "fold_iteration",
                                  "alpha",
                                  "n_genes",
                                  "n_views",
                                  "best_n_views",
                               "n_instances",

                                  "n_classes",


                                  "single_view_acc",
                                  "random_split_acc",
                                  "opt_split_acc",

                                  "random_split_old_OF",
                                  "opt_split_old_OF",
                                "mean_kdn_random_train",
                                "mean_kdn_opt_train",
                                "opt_easier_train",
                                "mean_kdn_random_test",
                                "mean_kdn_opt_test",
                                "opt_easier_test"])

#----------------------------------------------

Parallel(n_jobs = 1)(delayed(trainingFolds)(folder, 
                                            filename,
                                                 fold,
                                                 fold_iteration,
                                                 train_index_original, 
                                                 test_index, 
                                                 n_views) for [folder, filename, fold, fold_iteration, train_index_original, test_index, n_views] in register_list)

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
    