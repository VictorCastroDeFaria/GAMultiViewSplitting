import subprocess

import time
import json
import os

#with open('experimentFriedman.txt', 'r') as file:
#    commands = [line.strip() for line in file if line.strip()]
#    #sbatch_commands = json.load(file)

main_folder = "reordering_selectedCsvSetsCommands/WithReordering"
views_folders = ["5_views", "10_views", "20_views"]



for views_folder in views_folders:

    command_folder = f"{main_folder}/{views_folder}"

    command_files = os.listdir(command_folder)

    for file in command_files:
        path = f"{command_folder}/{file}"
        if os.path.isfile(path):
            with open(path, 'r') as file:
                commands = [line.strip() for line in file if line.strip()]



        # How many to run at once
            batch_size = 5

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
