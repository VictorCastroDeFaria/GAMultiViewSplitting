import subprocess

import time
import json


#with open('experimentFriedman.txt', 'r') as file:
#    commands = [line.strip() for line in file if line.strip()]
#    #sbatch_commands = json.load(file)



with open('command_file2.txt', 'r') as file:
    commands = [line.strip() for line in file if line.strip()]
#    #sbatch_commands = json.load(file)

# sbatch_commands = [['sbatch',
#  '--time=0-00:05:00',
#  '--job-name=sgd_kmeans_np20_km580',
#  '--cpus-per-task=1',
#  '--mem=10G',
#  '--output=/home/etsk/scratch/test/output_sgd_kmeans_np20_km580.txt',
#  '--error=/home/etsk/scratch/test/error_sgd_kmeans_np20_km580.txt',
#  '--account=def-menelau',
#  '--wrap',
#  '/home/etsk/projects/def-menelau/etsk/kvenvs/phd/bin/python3.12 /home/etsk/projects/def-menelau/etsk/FilesK/code/phd_ets/phd/prototype_test.py prot   --cluster-algo kmeans --dist-type poscentroid --n-clusters 580 --n-prototypes 20 --model-choices sgd --f-pred-path /home/etsk/scratch/test/predictions/predictions_sgd_kmeans --f-metric-path /home/etsk/scratch/test/metrics/metrics_sgd_kmeans --f-test-path /home/etsk/projects/def-menelau/etsk/FilesK/exp_results/reprod/databases/test/sgpds_signets --input-feat-path /home/etsk/projects/def-menelau/etsk/FilesK/databases/extracted_features/sgpds_signets.npz 2>> /home/etsk/scratch/test/log/sgd_kmeans_np20_km580.txt']]

#print(loaded_list)

#for sbatch_command in sbatch_commands:
#    
#    # Execute the sbatch command
#    time.sleep(1)
#    try:
#        result = subprocess.run(sbatch_command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
#        print("Job submitted successfully.")
#        print("SLURM Job ID:", result.stdout.decode().strip())
#    except subprocess.CalledProcessError as e:
#        print("Failed to submit job.")
#        print("Error:", e.stderr.decode().strip())

# Your list of commands
#commands = [
#    "echo Command 1",
#    "echo Command 2",
#    "echo Command 3",
#    "echo Command 4",
#    "echo Command 5",
#    "echo Command 6",
#    "echo Command 7",
#    "echo Command 8",
#    "echo Command 9"
#]
#
#commands = ["echo %cd%",
#           "echo %cd%",
#           "echo %cd%",
#           "echo %cd%",
#           "echo %cd%",
#           "echo %cd%",
#           "echo %cd%",
#           "echo %cd%",
#           "echo %cd%",
#           "echo %cd%",
#           ]


# How many to run at once
batch_size = 10

# Run in batches
for i in range(0, len(commands), batch_size):
    batch = commands[i:i + batch_size]

    # Start all commands in this batch
    print(len(batch))
    processes = [subprocess.Popen(cmd, shell=True) for cmd in batch]

    for command in batch:
        print("Command: ", command[60:100])
    
    # Wait for all to complete
    for p in processes:
        p.wait()
    time.sleep(1)
