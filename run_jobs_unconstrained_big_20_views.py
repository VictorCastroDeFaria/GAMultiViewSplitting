import subprocess

import time
import json
import os

#with open('experimentFriedman.txt', 'r') as file:
#    commands = [line.strip() for line in file if line.strip()]
#    #sbatch_commands = json.load(file)

command_folder = "BIG_unconstrained_selectedCsvSetsCommands/20_views"

command_files = os.listdir(command_folder)


for file in command_files:
    path = f"{command_folder}/{file}"
    if os.path.isfile(path):
        with open(path, 'r') as file:
            commands = [line.strip() for line in file if line.strip()]



    # How many to run at once
        batch_size = 20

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

