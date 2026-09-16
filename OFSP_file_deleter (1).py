import subprocess

import time
import json
import os


with open('files_to_delete.txt', 'r') as file:
    files_to_delete = [line.strip() for line in file if line.strip()]
    #sbatch_commands = json.load(file)



delete_folder = "OFSPcommands_Friedman"



for file in files_to_delete:
    print(f"{delete_folder}/{file}")

    file_path = f"{delete_folder}/{file}"

    os.remove(file_path)
    print(f"{file_path} has been deleted.")
    