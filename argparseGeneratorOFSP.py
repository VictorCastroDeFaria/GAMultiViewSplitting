import os

from hardnessFunctions import *
from geneticFunctionsInteger import *
from fileUtilities import *
import random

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

# Start the random seed
random_state = 15
random.seed(random_state)

query_list = []

great_folder = "selectedCsvSets"
smaller_folders = ['marianaSouzaSets', "smallSets", "bigSets"]

for smaller_folder in smaller_folders:
    folder_path = f"{great_folder}/{smaller_folder}"
    print(folder_path)
    files = os.listdir(folder_path)
    print(files)

    for n_views in [5, 10, 20]:

        for filename in files:
            
            all_path = f"{folder_path}/{filename}"
            print(all_path)

            working_dataset_df, target_variable = processCsvToDataFrame(all_path)

            # Data processing and specific parameters extraction
            n_genes = working_dataset_df.shape[1]
            n_instances = working_dataset_df.shape[0]

            print(n_genes, n_instances)

            # 10-fold cross validation 
            skf = StratifiedKFold(n_splits=10, random_state = random_state, shuffle = True)

            for fold, (train_index_original, test_index) in enumerate(skf.split(working_dataset_df, target_variable)):
                print("Fold: ", fold)

                query_list.append([all_path, train_index_original, test_index])

                # Varying the performance metric between accuracy and F1 score
                for performance_metric in ["accuracy", "f1"]: 

                    destination_folder = f"OFSP_selectedCsvSetsCommands/metric_{performance_metric}/{smaller_folder}/{n_views}_views"
                    checkFolder(destination_folder)

                    for fold_iteration in range(10):
                    
                        string_to_save = ""
                        
                        # Folder(s) where the datasets are stored:
                        string_to_save = string_to_save + "--folder " + str(folder_path) + " "

                        # Dataset's filename:
                        string_to_save = string_to_save + "--filename " + str(filename) + " "

                        # Fold number
                        string_to_save = string_to_save + "--fold " + str(fold) + " "

                        # Fold Iteration number
                        string_to_save = string_to_save + "--fold_iteration " + str(fold_iteration) + " "

                        # Number of Views for the Multi-View Learning
                        string_to_save = string_to_save + "--n_views " + str(n_views) + " "


                        # Number of Views for the Multi-View Learning
                        string_to_save = string_to_save + "--performance_metric " + performance_metric + " "

                        # Instance indexes for the original training (that will become training and validation) and test sets
                        string_to_save = string_to_save + "--train_index_original " + printAllListElements(train_index_original) + " "
                        string_to_save = string_to_save + "--test_index " + printAllListElements(test_index) + " "
    
                        with open(f"{destination_folder}/{filename}_fold{fold}_nviews{n_views}.txt", "a") as f:
                            
                            f.write("python OFSPbaseline.py " + string_to_save + "\n")
                            f.close()