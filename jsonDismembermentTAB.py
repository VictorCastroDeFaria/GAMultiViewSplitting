import random
import numpy as np
import os

import time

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

from xgboost import XGBClassifier

def dismemberJSONresults(json_dataset_path, experiments_keys, saving_folder):

    checkFolder(saving_folder)

    # Read the JSON file
    with open(json_dataset_path, 'r') as file:
       data_list = json.load(file)

    done_experiment_list = {key: [] for key in experiments_keys} 

    for item in data_list:
        filename = item["dataset"]
        fold = item["fold"]
        fold_iteration = item["fold_iteration"]
        n_views = item["n_views"]
        json_filename = f"{filename}_fold_{fold}_iteration_{fold_iteration}_{n_views}_views.json"
        #print(json_filename)

        path_to_save_json = f"{saving_folder}/{json_filename}"

        json_data_entry = {}

        for key in experiments_keys:
            json_data_entry[key] = item[key]

        #print(json_filename)
        saveExperimentResults(json_data_entry, file_path=path_to_save_json)

        #for key in experiments_keys:
        #    done_experiment_list[key].append(item[key])


    #experiments_results_df.drop(columns = ["folder"], inplace = True)

    #return done_experiment_list


#experiments_keys = ["folder", 'file', 'fold', 'fold_iteration', "n_classes", "best_view_split", "random_split", "train_index_original", "test_index"]


#folders = ["Results_Integer_mean-based_kDN_accuracy_5_views_constrained",
#           "Results_Integer_mean-based_kDN_accuracy_10_views_constrained",
#           "Results_Integer_mean-based_kDN_accuracy_20_views_constrained"]

folders = ["SmallSetsJson"]
#           "Results_Integer_mean-based_kDN_accuracy_10_views_constrained",
#           "Results_Integer_mean-based_kDN_accuracy_20_views_constrained"]


#experiments_keys = ["folder", 'dataset', 'fold', 'fold_iteration', "n_classes", "n_views", "best_view_split", "random_split", "train_index_original", "test_index"]

experiments_keys = ["folder", 'dataset', 'fold', 'fold_iteration', "n_classes", "n_views", "random_split", "best_view_split", "train_index_original", "test_index"]

for root_dir in folders:

    # Para cada pasta
    for root, dirs, files in os.walk(root_dir):
    
        for file in files:
            if file.endswith(".json"):
                print(f"path: {root}")
                print(f"file: {file}")
                full_path = os.path.join(root, file)

                file_prefix = file.split(".")[0]

                saving_folder = f"DISMEMBER_STACK/DISMEMBER_{file_prefix}"
    
                dismemberJSONresults(full_path, experiments_keys, saving_folder)

                print()



                # Get files in sorted order
                dismembered_files = sorted([
                    f for f in os.listdir(saving_folder)
                    if os.path.isfile(os.path.join(saving_folder, f))
                ])
                
                for file in dismembered_files:
                    if file.endswith(".lock"):
                        file_path = os.path.join(saving_folder, file)
                        #print(f"Deleting {file_path}")
                        os.remove(file_path)

                # New files list after .lock files removal
                dismembered_files = sorted([
                    f for f in os.listdir(saving_folder)
                    if os.path.isfile(os.path.join(saving_folder, f))
                ])                

                #print(dismembered_files)


                learning_command_prefix = "learningCommands"


                checkFolder(f"{learning_command_prefix}/{file_prefix}")

                # Process in batches of 10
                batch_size = 10

                for i in range(0, len(dismembered_files), batch_size):
                    batch = dismembered_files[i:i + batch_size]
                    #print(f"Batch {i // batch_size + 1}:")

                    for filename in batch:
                    
                        filename_prefix = filename.split(".")[0]
                        #print(filename_prefix)

                        string_to_save = " "

                        source_folder = saving_folder
                        source_file = filename

                        destination_folder = f"LEARNING_{file_prefix}"

                        string_to_save = string_to_save + "--source_folder " + str(source_folder) + " "

                        string_to_save = string_to_save + "--source_file " + str(source_file) + " "

                        string_to_save = string_to_save + "--destination_folder " + str(destination_folder) + " "    

                        #print(string_to_save)  

                        ##with open(f"{learning_command_folder}/{n_views}_views/{filename}_fold{fold}_nviews{n_views}.txt", "a") as f:
                        with open(f"{learning_command_prefix}/{file_prefix}/{filename_prefix}_batch_{i // batch_size + 1}.txt", "a") as f:
                                f.write("python learningSeparatelyStacked.py " + string_to_save + "\n")
                                f.close()

                        #file_path = os.path.join(folder_path, filename)
                        #with open(file_path, "r") as f:
                        #    content = f.read()
                        #print(f"  Read {filename}")

                print("-" * 40)