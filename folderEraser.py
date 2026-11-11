import os

def recursive_erasure(base_folder_path):
    if not os.path.exists(base_folder_path):
        print(f"Path not found: {base_folder_path}")
        return
        
    # Goes through the entire folder tree
    for root_folder, subfolders, arquivos in os.walk(base_folder_path, topdown=False):
        # Removing files from the folders
        for arquivo in arquivos:
            caminho_arquivo = os.path.join(root_folder, arquivo)
            try:
                os.remove(caminho_arquivo)
                print(f"Arquivo removido: {caminho_arquivo}")
            except Exception as e:
                print(f"Erro ao remover arquivo {caminho_arquivo}: {e}")

        # Remove the empty subfolders
        for subfolder in subfolders:
            subfolder_path = os.path.join(root_folder, subfolder)
            try:
                os.rmdir(subfolder_path)
                print(f"Removed folder: {subfolder_path}")
            except Exception as e:
                print(f"Error while removing folder {subfolder_path}: {e}")

    print("Processo concluído!")

folders_to_erase = ["DISMEMBER_NB", "learningCommands_NB"]

for folder_to_erase in folders_to_erase:
    recursive_erasure(f"{folder_to_erase}")
