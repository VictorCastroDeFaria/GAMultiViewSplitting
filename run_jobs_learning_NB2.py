import subprocess

import time
import json
import os

#with open('experimentFriedman.txt', 'r') as file:
#    commands = [line.strip() for line in file if line.strip()]
#    #sbatch_commands = json.load(file)

command_folder = "learningCommands_NB"

#command_subfolders = os.listdir(command_folder)

# Scanning for different datasets origins - Small sets, Big sets or Mariana Souza Sets
command_subfolders = [f for f in os.listdir(command_folder) if os.path.isdir(os.path.join(command_folder, f))]
command_subfolders = sorted(command_subfolders, reverse=True)

#command_subfolders = command_subfolders[:3]

print(command_subfolders)


for command_subfolder in command_subfolders:

    greater_path = f"{command_folder}/{command_subfolder}"


    command_files = os.listdir(greater_path)
    command_files = sorted(command_files)

    command_files = sorted(command_files, reverse=True)

    for file in command_files:
        path = f"{greater_path}/{file}"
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