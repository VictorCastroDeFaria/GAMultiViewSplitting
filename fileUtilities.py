import numpy as np
import pandas as pd
import os
import json
from filelock import FileLock, Timeout

#--------------------------------------------------------------------------------------------------------------------

def checkFolder(folder_name):
    if not os.path.isdir(folder_name):
        os.makedirs(folder_name)

#def checkFile(file_name):
#    if not os.path.exists(file_name):
#        os.makedirs(file_name)

def saveExperimentResults(data_entry, file_path):
    lock_path = file_path + ".lock"
    lock = FileLock(lock_path, timeout=60)  # waits 5 seconds max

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

#--------------------------------------------------------------------------------------------------------------------

def transformToDataFrame(npy_dataset):
    data = np.load(npy_dataset)
    data = pd.DataFrame(data)
    return data

def processCsvToDataFrame(csv_dataset):
    data = pd.read_csv(csv_dataset, header = None)
    print(data.shape)
    X_data, y_data = data.iloc[:,:-1], data.iloc[:,-1:]
    return X_data, y_data

def determineViews(folder):
    views = []
    
    files = os.listdir(folder)

    for file in files:
        filename = f'{folder}/{file}'
        
        if ".npy" not in filename[-5:]: # Checks the file formats
            break

        data = transformToDataFrame(filename)

        # Not class column vector
        if data.shape[1] > 1:
            views.append(data)
        else: # Class column Vector
            target_variable = data
            target_variable.columns = ['tgt']

    return views, target_variable

def concatenateViews(views):
    working_dataset_df = pd.concat([view for view in views],axis = 1)
    working_dataset_df.columns = [int(_) for _ in range(working_dataset_df.shape[1])]
    return working_dataset_df

def output_mean_and_std(list_of_lists):
    mean_list, std_list = [], []
    for item in list_of_lists:
        mean_list.append(np.mean(item))
        std_list.append(np.std(item))
    return mean_list, std_list

def extractFilenameCore(filename):
    # Remove the "_clean.csv" suffix from the filename
    return filename.replace('_clean.csv', '')

def appendFilenameCore(dataset_name: str):
    return (dataset_name + "_clean.csv")

def seconds_to_hms(total_seconds):
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{int(hours):02}:{int(minutes):02}:{int(seconds):02}"
