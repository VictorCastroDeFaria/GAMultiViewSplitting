import os
import argparse

def recursive_erasure(base_folder_path):
    if not os.path.exists(base_folder_path):
        print(f"Path not found: {base_folder_path}")
        return
        
    # Goes through the entire folder tree
    for root_folder, subfolders, files_to_delete in os.walk(base_folder_path, topdown=False):

        # Removing files from the folders
        for file_to_delete in files_to_delete:
            file_to_delete_path = os.path.join(root_folder, file_to_delete)
            try:
                os.remove(file_to_delete_path)
                print(f"Removed file: {file_to_delete_path}")
            except Exception as e:
                print(f"Error on removing file {file_to_delete_path}: {e}")

        # Remove the empty subfolders
        for subfolder in subfolders:
            subfolder_path = os.path.join(root_folder, subfolder)
            try:
                os.rmdir(subfolder_path)
                print(f"Removed folder: {subfolder_path}")
            except Exception as e:
                print(f"Error while removing folder {subfolder_path}: {e}")

    print("Erasure completed!")

# Creates the parser
parser = argparse.ArgumentParser(description="Argparse to receive arguments for dismembering the .json files for Learning Steps")

# Folder(s) where the files to delete are stored:
parser.add_argument("--folder", type=str, help="Folder to have its files erased")

# Extracting the arguments from the parser
args = parser.parse_args()
folder_to_erase = args.folder

print("Folder:", folder_to_erase, end = " ") 

recursive_erasure(f"{folder_to_erase}")
