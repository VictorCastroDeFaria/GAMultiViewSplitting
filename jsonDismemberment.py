import os
from hardnessFunctions import *
from fileUtilities import *
import warnings
warnings.filterwarnings("ignore")


def dismemberJSONresults(json_dataset_path, experiments_keys, saving_folder):

    checkFolder(saving_folder)

    # Read the JSON file
    with open(json_dataset_path, 'r') as file:
       data_list = json.load(file)

    #done_experiment_list = {key: [] for key in experiments_keys} 

    for item in data_list:
        filename = item["dataset"]
        fold = item["fold"]
        fold_iteration = item["fold_iteration"]
        n_views = item["n_views"]
        json_filename = f"{filename}_fold_{fold}_iteration_{fold_iteration}_{n_views}_views.json"

        path_to_save_json = f"{saving_folder}/{json_filename}"

        json_data_entry = {}

        for key in experiments_keys:
            json_data_entry[key] = item[key]

        saveExperimentResults(json_data_entry, file_path=path_to_save_json)


folders = ["bigSetsJson3"]
#           "Results_Integer_mean-based_kDN_accuracy_10_views_constrained",
#           "Results_Integer_mean-based_kDN_accuracy_20_views_constrained"]


experiments_keys = ["folder", 'dataset', 'fold', 'fold_iteration', "n_classes", "n_views", "best_view_split", "random_split", "train_index_original", "test_index"]

for root_dir in folders:

    # Para cada pasta
    for root, dirs, files in os.walk(root_dir):
    
        for file in files:
            if file.endswith(".json"):
                print(f"path: {root}")
                print(f"file: {file}")
                full_path = os.path.join(root, file)

                file_prefix = file.split(".")[0]

                saving_folder = f"DISMEMBER/DISMEMBER_{file_prefix}"
    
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

                    for filename in batch:
                    
                        filename_prefix = filename.split(".")[0]

                        string_to_save = " "

                        source_folder = saving_folder
                        source_file = filename

                        destination_folder = f"LEARNING_{file_prefix}"

                        string_to_save = string_to_save + "--source_folder " + str(source_folder) + " "

                        string_to_save = string_to_save + "--source_file " + str(source_file) + " "

                        string_to_save = string_to_save + "--destination_folder " + str(destination_folder) + " "    

                        with open(f"{learning_command_prefix}/{file_prefix}/{filename_prefix}_batch_{i // batch_size + 1}.txt", "a") as f:
                                f.write("python learningSeparatelyNB.py " + string_to_save + "\n")
                                f.close()


                print("-" * 40)





    