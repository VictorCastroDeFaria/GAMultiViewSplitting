import subprocess
import time
import os

command_folder = "ScoreMetric_selectedCsvSetsCommands"

score_metric_folders = os.listdir(command_folder)

for subfolder_1 in score_metric_folders:
    score_metric_path = f"{command_folder}/{subfolder_1}"

    datasets_folders = os.listdir(score_metric_path)

    for subfolder_2 in datasets_folders:
        dataset_path = f"{score_metric_path}/{subfolder_2}"

        views_folders = os.listdir(dataset_path)


        for subfolder_3 in views_folders:
            views_path = f"{dataset_path}/{subfolder_3}"

            for file in views_path:
                path = f"{views_path}/{file}"
                if os.path.isfile(path):
                    with open(f"{command_folder}/{file}", 'r') as file:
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
