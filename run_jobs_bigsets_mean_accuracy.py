import subprocess

import time
import json
import os

#with open('experimentFriedman.txt', 'r') as file:
#    commands = [line.strip() for line in file if line.strip()]
#    #sbatch_commands = json.load(file)

command_folder = "ScoreMetric_selectedCsvSetsCommands/kDN_mean_metric_accuracy/bigSets"

#command_subfolders = os.listdir(command_folder)

# Scanning for different datasets origins - Small sets, Big sets or Mariana Souza Sets
view_subfolders = [f for f in os.listdir(command_folder) if os.path.isdir(os.path.join(command_folder, f))]
view_subfolders = sorted(view_subfolders, reverse=True)


print(view_subfolders)


for view_subfolder in view_subfolders:

    print(view_subfolder)

    partial_path = f"{command_folder}/{view_subfolder}"

    command_files = os.listdir(partial_path)
    command_files = sorted(command_files)

    for file in command_files:
        path = f"{partial_path}/{file}"
        if os.path.isfile(path):
            with open(path, 'r') as file:
                commands = [line.strip() for line in file if line.strip()]


        # How many to run at once
            batch_size = 10

            # Run in batches
            for i in range(0, len(commands), batch_size):
                batch = commands[i:i + batch_size]

            # Start all commands in this batch
                print(len(batch))
                processes = [subprocess.Popen(cmd, shell=True) for cmd in batch]

                for command in batch:
                    print("Command: ", command[60:120])

            # Wait for all to complete
                for p in processes:
                    p.wait()
                time.sleep(2)

            # After finishing the batch, remove the file
            os.remove(path)
               #os.remove(f"{command_folder}/{file}") 