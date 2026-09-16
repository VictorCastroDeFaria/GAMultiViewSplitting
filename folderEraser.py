import os
import shutil

def apagar_recursivamente(caminho_base):
    if not os.path.exists(caminho_base):
        print(f"Caminho não encontrado: {caminho_base}")
        return
        
    # Percorre toda a árvore de diretórios
    for raiz, pastas, arquivos in os.walk(caminho_base, topdown=False):
        # Primeiro remove arquivos
        for arquivo in arquivos:
            caminho_arquivo = os.path.join(raiz, arquivo)
            try:
                os.remove(caminho_arquivo)
                print(f"Arquivo removido: {caminho_arquivo}")
            except Exception as e:
                print(f"Erro ao remover arquivo {caminho_arquivo}: {e}")

        # Depois remove pastas vazias
        for pasta in pastas:
            caminho_pasta = os.path.join(raiz, pasta)
            try:
                os.rmdir(caminho_pasta)
                print(f"Pasta removida: {caminho_pasta}")
            except Exception as e:
                print(f"Erro ao remover pasta {caminho_pasta}: {e}")

    print("Processo concluído!")

# Exemplo de uso

#caminhos = ["DISMEMBER_MS", "learningCommands_MsSets"]   # Altere aqui!

#caminhos = ["DISMEMBER", "DISMEMBER_TAB", "DISMEMBER_MS", "DISMEMBER_STACK", "learningCommands", "learningCommands_TAB","learningCommands_NB"]   # Altere aqui!

caminhos = ["DISMEMBER_NB", "learningCommands_NB"]

for caminho in caminhos:
    apagar_recursivamente(f"{caminho}")

#subfolders = ["kDN_entropy_metric_f1", "kDN_entropy_metric_accuracy", "kDN_mean_metric_f1", "kDN_mean_metric_accuracy"]

#view_folders = ["smallSets"]

#for subfolder in subfolders:
#    for view_folder in view_folders:
#        path = f"{caminho}/{subfolder}/{view_folder}"

#        apagar_recursivamente(path)
