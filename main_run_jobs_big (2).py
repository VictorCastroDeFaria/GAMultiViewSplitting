import subprocess

import time
import json
import os

#with open('experimentFriedman.txt', 'r') as file:
#    commands = [line.strip() for line in file if line.strip()]
#    #sbatch_commands = json.load(file)

command_file = "main_run_jobs_bigsets_commands.txt"



# How many to run at once
batch_size = 1

with open(command_file, 'r') as file:

    commands = [line.strip() for line in file if line.strip()]
    print(commands)
    
    # Run in batches
    for i in range(0, len(commands), batch_size):
        batch = commands[i:i + batch_size]

        # Start all commands in this batch
        print(len(batch))
        processes = [subprocess.Popen(cmd, shell=True) for cmd in batch]

    
        # Wait for all to complete
        for p in processes:
            p.wait()
        time.sleep(2)
        