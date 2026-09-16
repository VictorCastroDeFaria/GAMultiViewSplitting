import random
import numpy as np
import os

import time


def seconds_to_hms(total_seconds):
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{int(hours):02}:{int(minutes):02}:{int(seconds):02}"

from hardnessFunctions import *
#from geneticFunctionsInteger import *
from fileUtilities import *

from geneticFunctionsInteger4 import *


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

def trainingFolds(folder, filename, fold, fold_iteration, train_index_original, test_index, n_views, kDN_setting, performance_metric):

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
    print("Single View Accuracy: ", single_view_accuracy)
    print("Single View F1: ", single_view_f1)



    # Initializing random splits
    random_split = initializeIndividual(n_genes, n_views)
    
    # Make sure to assess the objective function with the original training data, along with the test data
    random_mean_accuracy = fitnessFunction(random_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf, kDN_setting = kDN_setting, performance_metric = "accuracy")
    # Make sure to assess the objective function with the original training data, along with the test data
    random_split_f1 = fitnessFunction(random_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf, kDN_setting = kDN_setting, performance_metric = "f1")
    random_split_oldOF = oldFitnessFunction(random_split, n_views, X_train_original_scaled, y_train_original, alpha)

    print(f"Random Split Score (accuracy): ", round(random_mean_accuracy,2), " F1 Score: ", round(random_split_f1,2))

    # There must be a different random state each time the GA is initialized, to be used in the Stratified Shuffle Split (Validation data reshuffling)
    random_shuffle_state = random.randint(1,100)
    print("Random Shuffle State", random_shuffle_state)

    # best_individual, best_score, mean_scores, max_scores, std_scores, population, mean_rand_scores, std_rand_scores, amount_unfeasible

    # Initializing optimized view splits    
    best_view_split, best_individual_score, mean_scores, max_scores, std_scores, last_population, mean_rand_scores, std_rand_scores, amount_unfeasible = geneticAlgorithmMetric(random_split,
                                                                                                                     n_views,
                                                                                                                    pop_size,
                                                                                                                    n_generations,
                                                                                                                    prob_crossover,
                                                                                                                    prob_mutation,
                                                                                                                    first_gen_mutation,
                                                                                                                    setting="maximize",
                                                                                                                    X_train_original = X_train_original,
                                                                                                                    y_train_original = y_train_original,
                                                                                                                    classifier = clf,
                                                                                                                    number_of_points = number_of_points,
                                                                                                                    random_shuffle_state = random_shuffle_state,
                                                                                                                    kDN_setting = kDN_setting,
                                                                                                                    performance_metric = performance_metric)

    first_solution, second_solution = last_population[0], last_population[1]

    best_n_views = countViews(best_view_split)

    # Make sure to assess the objective function with the original training data, along with the test data
    optimized_split_oldOF = oldFitnessFunction(best_view_split, best_n_views, X_train_original_scaled, y_train_original, alpha)
    optimized_mean_accuracy = fitnessFunction(best_view_split, best_n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf, kDN_setting = kDN_setting, performance_metric = "accuracy")
    optimized_split_f1 = fitnessFunction(random_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf, kDN_setting = kDN_setting, performance_metric = "f1")


    last_pop_scores = []
    for solution in last_population:
        last_pop_solution = fitnessFunction(solution, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf, kDN_setting = kDN_setting, performance_metric = "accuracy")
        last_pop_scores.append(last_pop_solution)
            
    with open(txt_file_path,'a') as file:
        file.write('Dataset: ' + filename + '\n')
        file.write('Fold: ' +  str(fold) + ' Fold Iteration: ' + str(fold_iteration) + '\n')
        file.write("Objective Function (last population acc on test set): " + str(last_pop_scores) + '\n')
        file.write('Number of Views: ' +  str(n_views) + '\n')
        file.write("Best OF score after halting: " + str(best_individual_score) + '\n')
        file.write("Mean OFs through AG execution: " + str(mean_scores) + '\n')
        file.write("Standard Deviation of OFs through AG execution" + str(std_scores) + "\n")
        file.write("Max OFs through AG execution: " + str(max_scores) + '\n')
        file.write("Mean Rand Scores through AG execution" + str(mean_rand_scores) + "\n")
        file.write("Std Rand Scores through AG execution" + str(std_rand_scores) + "\n")
        file.write("One Solution: " + str(first_solution) + '\n')
        file.write("Another Solution: " + str(second_solution) + '\n')
        file.write('\n')
        file.close()

    print("Mean Accuracies: (Optimized) ", optimized_mean_accuracy, " (Random) ",  random_mean_accuracy)

    random_minKDN_train = minimumTrainKDN(random_split, n_views, X_train_original_scaled, y_train_original)
    opt_minKDN_train = minimumTrainKDN(best_view_split, n_views, X_train_original_scaled, y_train_original)
        
    # Calculate how many instances are easier in the easiest view of the optmimized split
    # rather than in the easiest view of the random split (Train set)
    opt_easier_train = calculateSurpassing(random_minKDN_train, opt_minKDN_train)
        
    random_minKDN_test = minimumTestKDN(random_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf, kDN_setting, performance_metric)
    opt_minKDN_test = minimumTestKDN(best_view_split, n_views, X_train_original_scaled, y_train_original, X_test_scaled, y_test, clf, kDN_setting, performance_metric)
                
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
                  n_generations,
                  prob_mutation,
                  prob_crossover,
                  single_view_accuracy,
                  random_mean_accuracy,
                  optimized_mean_accuracy,
                  best_individual_score,
                  random_split_oldOF,
                  optimized_split_oldOF,
                  mean_kdn_random_train,
                mean_kdn_opt_train,
                opt_easier_train,
                mean_kdn_random_test,
                mean_kdn_opt_test,
                opt_easier_test])




    # Saving data to .json file step

    #json_file_path = f"{folder}_{filename}_results.json"

    json_data_entry = {

        "folder": folder,
        "dataset": filename,
        "fold": fold,
        "fold_iteration": fold_iteration,
        "n_genes": n_genes, # Number of genes (features)
        "n_views": n_views,
        "best_n_views": best_n_views,
        "n_instances": n_instances,
        "n_generations": n_generations, # Number of Generations - This is the max generation with halting via no improvement criteria
        'n_classes': n_classes, # Number of classes, since datasets are multiclass
        'alpha': alpha, # Instance-based difficulty measure threshold - for purposes other than optimization

        "prob_mutation": prob_mutation,
        "prob_crossover": prob_crossover,

        #----------------------------------------
        "best_view_split": best_view_split,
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
        "optimized_split_f1": optimized_split_f1, # Via Dynamic View Selection

        "best_individual_score": best_individual_score,
        "random_split_oldOF": random_split_oldOF,
        "optimized_split_oldOF": optimized_split_oldOF,

        "mean_kdn_random_train": mean_kdn_random_train,
        "mean_kdn_opt_train": mean_kdn_opt_train,

        # Calculate how many instances are easier in the easiest view of the optmimized split
        # rather than in the easiest view of the random split (Test set)
        "opt_easier_train": opt_easier_train,

        "mean_kdn_random_test": mean_kdn_random_test,
        "mean_kdn_opt_test": mean_kdn_opt_test,
        "generations": len(amount_unfeasible), # Number of overall generations (it may be below the maximum number of generations due to halting criteria)

        # Calculate how many instances are easier in the easiest view of the optmimized split
        # rather than in the easiest view of the random split (Test set)
        "opt_easier_test": opt_easier_test,
        #----------------------------------------
        "last_pop_scores": last_pop_scores, #  Objective Function (last population acc on test set)
        "best_individual_score": best_individual_score, # Best OF score after halting
        "mean_scores": mean_scores, # Mean OFs through AG execution
        "std_scores": std_scores, # Standard Deviation of OFs through AG execution
        "max_scores": max_scores, # Max OFs through AG execution
        "mean_rand_scores": mean_rand_scores, # Mean Rand Scores through AG execution
        "std_rand_scores": std_rand_scores, # Std Rand Scores through AG execution
        "amount_unfeasible": amount_unfeasible # The amount of unfeasible solutions through the AG execution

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

# Mutation and Crossover Rates:
parser.add_argument("--prob_mutation", type=float, help="Probability of Mutation")
parser.add_argument("--prob_crossover", type=float, help="Probability of Crossover")

#prob_mutation = 0.05
#prob_crossover = 0.50

# Maximum Number of Generations
parser.add_argument("--n_generations", type=int, help="Maximum Number of Generations")
#n_generations = 50

# Population size
parser.add_argument("--pop_size", type=int, help="Population Size")
#pop_size = 20

# Number of Crossover points
parser.add_argument("--number_of_points", type=int, help="Number of Crossover points")
#number_of_points = 2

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

# How to estimate kDN for query instances
parser.add_argument("--kDN_setting", type=str, help="Mean or entropy, how to mestimate query kDN")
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
prob_mutation = args.prob_mutation
prob_crossover = args.prob_crossover
n_generations = args.n_generations
pop_size = args.pop_size
number_of_points = args.number_of_points
alpha = args.alpha
n_views = args.n_views

train_index_original = args.train_index_original
test_index = args.test_index

kDN_setting = args.kDN_setting
performance_metric = args.performance_metric

print("Alpha: ", alpha, end = " ")

register_list = [[folder, filename, fold, fold_iteration, train_index_original, test_index, n_views, kDN_setting, performance_metric]]

print("Folder:", folder, end = " ") 
time.sleep(0.2)
print("File:", filename, end = " ")
time.sleep(0.2)
print("Fold:", fold, end = " ")
time.sleep(0.2)
print("Fold Iteration: ", fold_iteration, end = " ")
time.sleep(0.2)
print("Mutation Probability: ", prob_mutation, end = " ")
time.sleep(0.2)
print("Crossover Probability:", prob_crossover, end = " ")
time.sleep(0.2)
print("Number of Generations:", n_generations, end = " ")
time.sleep(0.2)
print("Population size:", pop_size, end = " ")
time.sleep(0.2)
print("Number of Crossover Points:", number_of_points)
time.sleep(0.2)
print("Alpha:", alpha)
time.sleep(0.2)
print("Number of Views:", n_views)
time.sleep(0.2)
print("kDN estimation: ", kDN_setting)
time.sleep(0.2)

print("performance_metric", performance_metric)
time.sleep(0.2)

#print("Training data indexes (First 5 ones):", train_index_original[:5])
#time.sleep(0.2)
#print("Test data indexes (First 5 ones):", test_index[:5])
#time.sleep(0.2)

saving_folder = f"BIG_Results_Integer_{kDN_setting}-based_kDN_{performance_metric}_{n_views}_views_constrained"

checkFolder(saving_folder)

json_file_path = f"{saving_folder}/Integer_{kDN_setting}-based_kDN_{performance_metric}_{n_views}_views_constrained.json"
csv_file_path = f"{saving_folder}/Integer_{kDN_setting}-based_kDN_{performance_metric}_{n_views}_views_constrained.csv"
txt_file_path = f"{saving_folder}/Integer_{kDN_setting}-based_kDN_{performance_metric}_{n_views}_views_constrained.txt"

first_gen_mutation = 0.5


#register_list.append([folder, filename, fold, fold_iteration, train_index_original, test_index, n_views])

#----------------------------------------------

#def checkFile(file_name):
#    if not os.path.exists(file_name):
#        os.makedirs(file_name)
if not os.path.exists(csv_file_path):
    with open(csv_file_path,'a') as file:
        data_writer = csv.writer(file, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL,lineterminator = '\n')
    
        data_writer.writerow(["folder",
                              "filename",
                                "fold",
                                "fold_iteration",
                                "alpha",
                                "n_genes",
                                "n_views",
                                "best_n_views",
                               "n_instances",
                                "n_generations",
                                "prob_mutation",
                                "prob_crossover",
                                "single_view_accuracy",
                                "random_mean_accuracy",
                                "optimized_mean_accuracy",
                                "best_individual_score",
                                "random_split_old_OF",
                                "opt_split_old_OF",
                                "mean_kdn_random_train",
                                "mean_kdn_opt_train",
                                "opt_easier_train",
                                "mean_kdn_random_test",
                                "mean_kdn_opt_test",
                                "opt_easier_test"])
#----------------------------------------------
#----------------------------------------------

time1 = time.time()

Parallel(n_jobs = 1)(delayed(trainingFolds)(folder, 
                                            filename,
                                                 fold,
                                                 fold_iteration,
                                                 train_index_original, 
                                                 test_index, 
                                                 n_views,
                                                 kDN_setting, 
                                                 performance_metric) for [folder, filename, fold, fold_iteration, train_index_original, test_index, n_views, kDN_setting, performance_metric] in register_list)

time2 = time.time()

# Clear the line and print the bar
print("Elapsed time: ", seconds_to_hms(time2 - time1), flush=True)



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
    
