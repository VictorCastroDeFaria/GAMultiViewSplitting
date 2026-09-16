import subprocess

import time
import json
import os

#with open('experimentFriedman.txt', 'r') as file:
#    commands = [line.strip() for line in file if line.strip()]
#    #sbatch_commands = json.load(file)

command_folder = "Extra_OFSP_selectedCsvSetsCommands"

#command_subfolders = os.listdir(command_folder)

# Scanning for different datasets origins - Small sets, Big sets or Mariana Souza Sets
command_subfolders = [f for f in os.listdir(command_folder) if os.path.isdir(os.path.join(command_folder, f))]
command_subfolders = sorted(command_subfolders, reverse=True)

# Primeira pasta: Modos de estimar kDN e métrica de desempenho dos modelos
print("Command Subfolders: ")
print(command_subfolders)


for command_subfolder in command_subfolders:

    greater_path = f"{command_folder}/{command_subfolder}"

    # Segunda pasta: a origem dos dados
    categories_folders = os.listdir(greater_path)
    print("Categories Folders: ")
    print(categories_folders)

    for categories_folder in categories_folders:

        smaller_path = f"{greater_path}/{categories_folder}"
        #greater_path = f"{command_folder}/{command_subfolder}"


        # Scanning for different number of Views - 5, 10 or 20 views
        view_subfolders = os.listdir(smaller_path)
        view_subfolders = sorted(view_subfolders, reverse=True)


        for view_subfolder in view_subfolders:


            print("View Subfolder:")
            print(view_subfolder)

            partial_path = f"{smaller_path}/{view_subfolder}"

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