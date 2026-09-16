import os

from hardnessFunctions import *
from geneticFunctionsInteger import *
from fileUtilities import *

from geneticFunctionsInteger2 import *


from sklearn.model_selection import StratifiedKFold

###############################

import warnings
warnings.filterwarnings("ignore")


def printAllListElements(query_list):
    query_string = ""
    for element in query_list[:-1]:
        query_string = query_string + str(element) + " "
    query_string = query_string + str(query_list[-1])
    return query_string



prob_mutation = 0.05
prob_crossover = 0.5
n_generations = 50
pop_size = 20
number_of_points = 2
alpha = 0.5

# Iniciar o gerador de números aleatórios para funções que pedem random_state (como StratifiedKFold e StratifiedShuffleSplit)
random_state = 15
# Iniciar o gerador de números aleatórios
random.seed(15)


query_list = []

great_folder = "selectedCsvSets"
#smaller_folders = ['marianaSouzaSets', "bigSets"]
smaller_folders = ["marianaSouzaSets"]
#smaller_folders = ["bigSets"]
#smaller_folders = ["smallSets"]

#allowed_files = ["auto5.csv",
#                "fri_c1_250_50.csv",
#                "fri_c1_500_50.csv",
#                "fri_c1_1000_50.csv",
#                "fri_c2_100_50.csv",
#                "fri_c4_100_100.csv",
#                "fri_c4_100_50.csv",
#                "lsvt.csv",
#                "hill-valley_php3isjYz.csv",
#                "hill-valley_phpoW7Dbi.csv",
#                "robot-failures-lp4_php44ZCDh.csv"]

#allowed_files = ["fri_c0_100_50.csv"]

#destination_folder = "reordering_selectedCsvSetsCommands/December25"
#
#checkFolder(destination_folder)

for smaller_folder in smaller_folders:
    folder_path = f"{great_folder}/{smaller_folder}"
    print(folder_path)
    files = os.listdir(folder_path)
    print(files)

    for n_views in [5, 10, 20]:

        #checkFolder(f"{destination_folder}/{n_views}_views")

        for filename in files:

            #if filename not in allowed_files:
            #    continue
            
            all_path = f"{folder_path}/{filename}"
            print(all_path)


            working_dataset_df, target_variable = processCsvToDataFrame(all_path)

            # Extração dos dados e determinação de parâmetros espefícicos
            n_genes = working_dataset_df.shape[1]
            n_instances = working_dataset_df.shape[0]

            print(n_genes, n_instances)


            #10-fold cross validation 
            skf = StratifiedKFold(n_splits=10, random_state = random_state, shuffle = True)

            for fold, (train_index_original, test_index) in enumerate(skf.split(working_dataset_df, target_variable)):
                print("Fold: ", fold)
                #print("Training:", printAllListElements(train_index_original))
                #print("Test:", printAllListElements(test_index))

                query_list.append([all_path, train_index_original, test_index])

                #for kDN_setting in ["mean", "entropy"]:# [2%, 4%, 6%, 8%, 10%]
                for kDN_setting in ["entropy"]:# [2%, 4%, 6%, 8%, 10%]
                    for performance_metric in ["accuracy", "f1"]: # [25%, 30%, 35%, 40%, 45%, 50%]
                    #for performance_metric in ["f1"]: # [25%, 30%, 35%, 40%, 45%, 50%]

                        destination_folder = f"ScoreMetric_selectedCsvSetsCommands/kDN_{kDN_setting}_metric_{performance_metric}/{smaller_folder}/{n_views}_views"

                        #print(destination_folder)

                        checkFolder(destination_folder)

                        for fold_iteration in range(10):
                        
                            string_to_save = ""

                            # Folder(s) where the datasets are stored:
                            #print("--folder", end = " ")
                            string_to_save = string_to_save + "--folder " + str(folder_path) + " "

                            # Dataset's filename:
                            #print("--filename", end = " ")
                            string_to_save = string_to_save + "--filename " + str(filename) + " "

                            # Fold number
                            #print("--fold", end = " ")
                            string_to_save = string_to_save + "--fold " + str(fold) + " "

                            # Fold Iteration number
                            #print("--fold_iteration", end = " ")
                            string_to_save = string_to_save + "--fold_iteration " + str(fold_iteration) + " "

                            # Mutation and Crossover Rates:
                            #print("--prob_mutation", end = " ")
                            string_to_save = string_to_save + "--prob_mutation " + str(prob_mutation) + " "

                            #print("--prob_crossover", end = " ")
                            string_to_save = string_to_save + "--prob_crossover " + str(prob_crossover) + " "

                            #prob_mutation = 0.05
                            #prob_crossover = 0.50

                            # Maximum Number of Generations
                            #print("--n_generations", end = " ")
                            string_to_save = string_to_save + "--n_generations " + str(n_generations) + " "
                            #n_generations = 50

                            # Population size
                            #print("--pop_size",end = " ")
                            string_to_save = string_to_save + "--pop_size " + str(pop_size) + " "
                            #pop_size = 20

                            # Number of Crossover points
                            #print("--number_of_points", end = " ")
                            string_to_save = string_to_save + "--number_of_points " + str(number_of_points) + " "
                            #number_of_points = 2

                            # Instance Hardness Threshold
                            #print("--alpha", end = " ")
                            string_to_save = string_to_save + "--alpha " + str(alpha) + " "
                            #alpha = 0.5 

                            # Random State seting
                            random_state = 15

                            # Initialize the random state
                            random.seed(random_state)

                            ## Amount of iterations through which each fold will be executed
                            #fold_iterations = 10

                            # Number of Views for the Multi-View Learning
                            #print("--n_views", end = " ")
                            string_to_save = string_to_save + "--n_views " + str(n_views) + " "

                            # kDN estimation method (mean or entropy)
                            #print("--n_views", end = " ")
                            string_to_save = string_to_save + "--kDN_setting " + kDN_setting + " "

                            # Number of Views for the Multi-View Learning
                            #print("--n_views", end = " ")
                            string_to_save = string_to_save + "--performance_metric " + performance_metric + " "

                            # Índices dos exemplos de treinamento (original, que vão virar treino e validação) e teste
                            #print("--train_index_original", end = " ")
                            string_to_save = string_to_save + "--train_index_original " + printAllListElements(train_index_original) + " "
                            #printAllListElements(train_index_original)
                            #print("--test_index")
                            string_to_save = string_to_save + "--test_index " + printAllListElements(test_index) + " "
                            #print(string_to_save)

                            

                            with open(f"{destination_folder}/{filename}_fold{fold}_nviews{n_views}.txt", "a") as f:

                            #with open(f"{destination_folder}/{n_views}_views/{filename}_nviews{n_views}.txt", "a") as f:
                                
                                f.write("python syntheticIntegerScoreMetric.py " + string_to_save + "\n")
                                f.close()