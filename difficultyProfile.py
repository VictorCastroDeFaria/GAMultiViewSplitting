import random
import numpy as np
import os

import time

from hardnessFunctions import *
#from geneticFunctionsInteger import *
from fileUtilities import *

from geneticFunctionsInteger2 import *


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

# Cria o parser
parser = argparse.ArgumentParser(description="Argparse to receive arguments for the AG execution")

#(folder, 
#filename,
#fold,
#fold_iteration,
#train_index_original, 
#test_index, 
#n_views)

from filelock import FileLock, Timeout

def saveExperimentResults(data_entry, file_path):
    lock_path = file_path + ".lock"
    lock = FileLock(lock_path, timeout=5)  # waits 5 seconds max

    try:
        with lock:
            # Read existing data
            if os.path.exists(file_path):
                with open(file_path, "r") as f:
                    try:
                        data = json.load(f)
                        if not isinstance(data, list):
                            data = [data]
                    except json.JSONDecodeError:
                        data = []
            else:
                data = []

            # Append new entry
            data.append(data_entry)

            # Write back
            with open(file_path, "w") as f:
                json.dump(data, f, indent=4)

            print(f"Saved new experiment entry. Total entries: {len(data)}")
    except Timeout:
        print("Could not acquire lock to write experiment results.")




def learningFolds(folder, 
                  filename, 
                  fold, 
                  fold_iteration, 
                  train_index_original, 
                  test_index, 
                  n_views, 
                  GAMVS_split):

    dataset_path = f"{folder}/{filename}"

    working_dataset_df, target_variable = processCsvToDataFrame(dataset_path)

    # Data extraction and specific parameters:
    n_genes = working_dataset_df.shape[1]
    n_instances = working_dataset_df.shape[0]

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
    random_split = integerReorder(random_split)

    # Make sure to assess the objective function with the original training data, along with the test data
    random_split_oldOF = oldFitnessFunction(random_split, n_views, X_train_original_scaled, y_train_original, alpha)


    # best_individual, best_score, mean_scores, max_scores, std_scores, population, mean_rand_scores, std_rand_scores, amount_unfeasible

    # Make sure to assess the objective function with the original training data, along with the test data
    optimized_split_oldOF = oldFitnessFunction(GAMVS_split, n_views, X_train_original_scaled, y_train_original, alpha)


    # Solution Decoder

    random_splits_decoded = solutionDecoder(random_split, n_views)
    GAMVS_split_decoded = solutionDecoder(GAMVS_split, n_views)


    # Minimum kDN profile for each split
    
    random_minKDN_train = minimumTrainKDN(random_split, n_views, X_train_original_scaled, y_train_original)
    opt_minKDN_train = minimumTrainKDN(GAMVS_split, n_views, X_train_original_scaled, y_train_original)
        
    # Calculate how many instances are easier in the easiest view of the optmimized split
    # rather than in the easiest view of the random split (Train set)
    opt_easier_train = calculateSurpassing(random_minKDN_train, opt_minKDN_train)
        
    random_minKDN_test = minimumTestKDN(random_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf)
    opt_minKDN_test = minimumTestKDN(GAMVS_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf)
                
    # Calculate how many instances are easier in the easiest view of the optmimized split
    # rather than in the easiest view of the random split (Test set, estimated kDN)
    opt_easier_test = calculateSurpassing(random_minKDN_test, opt_minKDN_test)

    mean_kdn_random_train = np.mean(random_minKDN_train)
    mean_kdn_opt_train = np.mean(opt_minKDN_train)

    mean_kdn_random_test = np.mean(random_minKDN_test)
    mean_kdn_opt_test = np.mean(opt_minKDN_test)


    # Training Random Hardness profile
    hardness_dict_random_train = hardnessProfileTrain(random_split, n_views, X_train_original_scaled, y_train_original, alpha)

    # Training Optimized Hardness profile
    hardness_dict_opt_train = hardnessProfileTrain(GAMVS_split, n_views, X_train_original_scaled, y_train_original, alpha)

    # Testing Random Hardness profile
    hardness_dict_random_test = hardnessProfileTest(random_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, alpha)

    # Testing Optimized Hardness profile
    hardness_dict_opt_test = hardnessProfileTest(GAMVS_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, alpha)

    #print("Dicionário de: ",hardness_dict_random_train)
    #print("Dicionário de: ",hardness_dict_opt_train)
    #print("Dicionário de: ",hardness_dict_random_test)
    #print("Dicionário de: ",hardness_dict_opt_test)


    # Writing easy instances distribution according to the number of views
    #names = ["Distribution Random Split Train", 
    #        "Distribution Optimized Split Train", 
    #        "Distribution Random Split Test", 
    #        "Distribution Optimized Split Test"]

    easy_instances_dist_random_train = []
    easy_instances_dist_opt_train = []
    easy_instances_dist_random_test = []
    easy_instances_dist_opt_test = []

    easy_instances_dist_lists = [
        easy_instances_dist_random_train,
        easy_instances_dist_opt_train,
        easy_instances_dist_random_test,
        easy_instances_dist_opt_test,
    ]
    for index, item in enumerate([hardness_dict_random_train,
                                    hardness_dict_opt_train,
                                        hardness_dict_random_test,
                                        hardness_dict_opt_test]):
        
        easy_instances_dist = easy_instances_dist_lists[index]

        print("Dicionário: ", item)

        sorted_keys = sorted(item.keys())
        #file.write(names[index] + ' (Total Number of Views: ' +  str(n_views) + ") \n")
        for number_of_views in range(n_views + 1):
            if number_of_views in sorted_keys:
                print("Easy in " + str(number_of_views) + " Views: " + str(item[number_of_views]) + " \n")
                easy_instances_dist.append(item[number_of_views])
            else:
                print("Easy in " + str(number_of_views) + " Views: " + str(0) + " \n")
                easy_instances_dist.append(0)
        print(easy_instances_dist)
        #file.write(" \n")
    print(easy_instances_dist_lists)
    
    #-------------------------------------------------------- 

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
        #"n_generations": n_generations, # Number of Generations - This is the max generation with halting via no improvement criteria

        #----------------------------------------
        "GAMVS_split": GAMVS_split,
        "random_split": random_split,


        #"best_individual_score": best_individual_score,
        "random_split_oldOF": random_split_oldOF,
        "optimized_split_oldOF": optimized_split_oldOF,
        
        "easy_instances_dist_random_train": easy_instances_dist_random_train, # Distribution of how many instances are easy in exactly each amount of views, on train data and random split
        "easy_instances_dist_opt_train": easy_instances_dist_opt_train, # Distribution of how many instances are easy in exactly each amount of views, on train data and GAMVS split
        "easy_instances_dist_random_test": easy_instances_dist_random_test, # Distribution of how many instances are easy in exactly each amount of views, on test data and random split
        "easy_instances_dist_opt_test": easy_instances_dist_opt_test, # Distribution of how many instances are easy in exactly each amount of views, on test data and GAMVS split


        "mean_kdn_random_train": mean_kdn_random_train,
        "mean_kdn_opt_train": mean_kdn_opt_train,

            # Calculate how many instances are easier in the easiest view of the optmimized split
            # rather than in the easiest view of the random split (Test set)
        "opt_easier_train": opt_easier_train,

        "mean_kdn_random_test": mean_kdn_random_test,
        "mean_kdn_opt_test": mean_kdn_opt_test,
        #"generations": len(amount_unfeasible), # Number of overall generations (it may be below the maximum number of generations due to halting criteria)

            # Calculate how many instances are easier in the easiest view of the optmimized split
            # rather than in the easiest view of the random split (Test set)
        "opt_easier_test": opt_easier_test,
        #----------------------------------------
        #"last_pop_scores": last_pop_scores, #  Objective Function (last population acc on test set)
        #"best_individual_score": best_individual_score, # Best OF score after halting
        #"mean_scores": mean_scores, # Mean OFs through AG execution
        #"std_scores": std_scores, # Standard Deviation of OFs through AG execution
        #"max_scores": max_scores, # Max OFs through AG execution
        #"mean_rand_scores": mean_rand_scores, # Mean Rand Scores through AG execution
        #"std_rand_scores": std_rand_scores, # Std Rand Scores through AG execution
        #"amount_unfeasible": amount_unfeasible # The amount of unfeasible solutions through the AG execution

    }

    saveExperimentResults(json_data_entry, file_path=json_file_path)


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


# Folder(s) where the datasets are stored:
parser.add_argument("--folder", type=str, help="Folder where the dataset is stored")

# Dataset's filename:
parser.add_argument("--filename", type=str, help="Dataset's filename")

# Fold number
parser.add_argument("--fold", type=int, help="Fold number")

# Fold Iteration number
parser.add_argument("--fold_iteration", type=int, help="Fold Iteration number")

## Mutation and Crossover Rates:
#parser.add_argument("--prob_mutation", type=float, help="Probability of Mutation")
#parser.add_argument("--prob_crossover", type=float, help="Probability of Crossover")

#prob_mutation = 0.05
#prob_crossover = 0.50

## Maximum Number of Generations
parser.add_argument("--n_generations", type=int, help="Maximum Number of Generations")
##n_generations = 50

## Population size
#parser.add_argument("--pop_size", type=int, help="Population Size")
##pop_size = 20

## Number of Crossover points
#parser.add_argument("--number_of_points", type=int, help="Number of Crossover points")
##number_of_points = 2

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

#parser.add_argument('--random_split', type=int, nargs="+", help='List of lists for the randomly-generated splits')

parser.add_argument('--GAMVS_split', type=int, nargs="+", help='List of lists for the splits obtained via GAMVS')

# Faz o parsing dos argumentos
args = parser.parse_args()

# Passagem dos argumentos para variáveis

folder = args.folder
filename = args.filename
fold = args.fold
fold_iteration = args.fold_iteration

n_generations = args.n_generations

alpha = args.alpha
n_views = args.n_views

train_index_original = args.train_index_original
test_index = args.test_index

#random_split = json.loads(args.random_split)
GAMVS_split = args.GAMVS_split

print("Alpha: ", alpha)

register_list = [[folder, filename, fold, fold_iteration, train_index_original, test_index, n_views, GAMVS_split]]

print("Folder:", folder) 
time.sleep(0.2)
print("File:", filename)
time.sleep(0.2)
print("Fold:", fold)
time.sleep(0.2)
print("Fold Iteration: ", fold_iteration)
time.sleep(0.2)
#print("Number of Generations:", n_generations)
#time.sleep(0.2)
#print("Population size:", pop_size)
#time.sleep(0.2)
#print("Number of Crossover Points:", number_of_points)
#time.sleep(0.2)
print("Alpha:", alpha)
time.sleep(0.2)
print("Number of Views:", n_views)
time.sleep(0.2)
print("Training data indexes (First 5 ones):", train_index_original[:5])
time.sleep(0.2)
print("Test data indexes (First 5 ones):", test_index[:5])
time.sleep(0.2)

print("GAMVS_split:", GAMVS_split)
time.sleep(0.2)

json_file_path = f"experiment_difficulty_profile_results.json"

#first_gen_mutation = 0.5


#register_list.append([folder, filename, fold, fold_iteration, train_index_original, test_index, n_views])

#----------------------------------------------

#----------------------------------------------

#def learningFolds(folder, 
#                  filename, 
#                  fold, 
#                  fold_iteration, 
#                  train_index_original, 
#                  test_index, 
#                  n_views, 
#                  GAMVS_split):


Parallel(n_jobs = 1)(delayed(learningFolds)(folder, 
                                            filename,
                                            fold,
                                            fold_iteration,
                                            train_index_original, 
                                            test_index, 
                                            n_views,
                                            GAMVS_split) for [folder, filename, fold, fold_iteration, train_index_original, test_index, n_views, GAMVS_split] in register_list)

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
    