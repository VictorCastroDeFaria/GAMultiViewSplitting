from collections import Counter
import random
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
import pandas as pd
from sklearn.metrics import accuracy_score, rand_score

import scipy.special

import itertools

from hardnessFunctions import *

def countViews(solution):
    return len(set(solution))

def integerReorder(solution):
    # Dictionary to store the first appearance of each element
    first_appearance = {}
    reordered_solution = []
    
    # Iterate over the array and track first appearances
    for i, num in enumerate(solution):
        if num not in first_appearance:
            first_appearance[num] = len(first_appearance)  # Assign a new rank based on first appearance
        reordered_solution.append(first_appearance[num])
    
    return reordered_solution

#-----------------------------------------

def checkFeasibility(solution:list, n_views):
    # For the integer encoding, a feasible solution is the one that has all views
    solution_decoded = solutionDecoder(solution, n_views)
    return hasAllViews(solution_decoded)

def hasAllViews(solution_dict:dict):
    return not np.any([item == [] for item in solution_dict.values()])

# Transforms a decoded view split, as a dictionary, into an integer-encoded list
def solutionEncoder(decoded_splits):
    max_feature = -1
    
    for key in decoded_splits.keys():
        #print(key, ": ", decoded_splits[key])
        if np.max(decoded_splits[key]) > max_feature:
            max_feature = np.max(decoded_splits[key])

    encoded_solution = [0 for _ in range(max_feature + 1)]
    print(len(encoded_solution))

    for key in decoded_splits.keys():
        #print(decoded_splits[key])
        for entry in decoded_splits[key]:
            #print(entry)
            encoded_solution[entry] = key

    return encoded_solution

# Transforma um vetor de estrutura de solução em um dicionário que mapeia atributos para as views
def solutionDecoder(solution: list, n_views: int):
    # Verificar o número de diferentes visões no vetor de solução
    solution_dict = {}

    # Criar lista para cada chave (complexidade linear)
    for view in range(n_views):
        solution_dict[view] = []

    # Associar índices de colunas a cada chave (complexidade linear)
    for item, index in zip(solution, range(len(solution))): # Dá pra trocar isso por enumerate?
        solution_dict[item].append(index)
    
    return solution_dict

def kdnPerView(solution: list, n_views: int, dataset, target_variable):
    # solution: estrutura de solução
    #target_variable = target_variable.values.ravel()
    solution_decoded = solutionDecoder(solution, n_views)
    #print(solution_decoded)
        
    kDN_series = []
    for key in solution_decoded.keys():
        #print("B[key]:", solution_decoded[key])
        #print("Key:",key)
        columns = solution_decoded[key]
        #print(columns)
        X_data = dataset[columns].values
        # Tem a desvantagem de ter que elencar a variável alvo como 'tgt' 
        # print(data_to_extract.head())
        df_meta_feat, _ = kdn_score(X_data, target_variable, 7)
        #print(df_meta_feat.shape)
        # tem que ter uma variável "dummy" pra receber o ssegundo retorno de kdn_score
        
        kDN_series.append(df_meta_feat)

    return kDN_series
    #return easyInstancesCount(kDN_series, alpha)

def oldFitnessFunction(solution: list, n_views: int, dataset, target_variable, alpha:float):
    # Caso alguma visão esteja faltando:
    if not checkFeasibility(solution, n_views):
        return 0 # Valor arbitrariamente pequeno 
    
    target_variable_values = target_variable.values.ravel()
    
    kdn_per_view = kdnPerView(solution, n_views, dataset, target_variable_values)
    return easyInstancesCount(kdn_per_view, alpha)/dataset.shape[0]


def fitnessFunction(solution: list, n_views, X_train, y_train, X_test, y_test, classifier):
    # Importante: é presumido que dataset e target_variable sejam pandas dataframes aqui
    # solution: estrutura de solução
    decoded_splits = solutionDecoder(solution,n_views)

    # Caso alguma visão esteja faltando:
    if not hasAllViews(decoded_splits):
        print("UNFEASIBLE")
        return 0 # Valor arbitrariamente pequeno

    #return kDN_series[0]
    fitness_accuracy, _ = faramarzLearning(X_train, X_test, y_train, y_test, decoded_splits, classifier)
    return fitness_accuracy

def faramarzLearning(X_train, X_test, y_train, y_test, decoded_splits, classifier):
    query_kDN_per_view = []
    outputs_per_view = []
    
    # For each view
    for key in decoded_splits.keys():

        columns = decoded_splits[key]
        X_train_view = X_train[columns].values
        X_test_view = X_test[columns].values
        
        y_train_values = y_train.values.ravel()
        y_test_values = y_test.values.ravel()
        query_estimate_kDN = querySamplekDN(X_train_view, y_train_values, 7, X_test_view)
        query_estimate_kDN = np.round(query_estimate_kDN,2)
        # tem que ter uma variável "dummy" pra receber o segundo retorno de kdn_score
        
        query_kDN_per_view.append(query_estimate_kDN)
        
        # Training step - needs to be done to allow access to different models for each instance
        model = classifier.fit(X_train_view, y_train_values)
        outputs_view = model.predict(X_test_view)
        outputs_per_view.append(outputs_view)
       
    dynamically_selected_outputs = []
    each_instance_min_kdn = []

    for instance_index in range(len(outputs_per_view[0])):
        instance_kDN_per_view = [query_kDN_per_view[_][instance_index] for _ in range(len(outputs_per_view))]
        easiest_view_kDN = np.min(instance_kDN_per_view)
        easiest_view_index = instance_kDN_per_view.index(easiest_view_kDN)

        dynamically_selected_outputs.append(outputs_per_view[easiest_view_index][instance_index])
        each_instance_min_kdn.append(easiest_view_kDN)

    faramarz_accuracy = accuracy_score(y_test_values, dynamically_selected_outputs)
    
    return faramarz_accuracy, each_instance_min_kdn

def stackedAggregation(X_train, X_test, y_train, y_test, decoded_splits, classifier, meta_classifier):

	# Auxiliar data structures
    train_outputs_matrix = []
    test_outputs_matrix = []
    
    # For each view
    for key in decoded_splits.keys():

        columns = decoded_splits[key]
        X_train_view = X_train[columns].values
        X_test_view = X_test[columns].values
        
        y_train_values = y_train.values.ravel()
        y_test_values = y_test.values.ravel()         
        
        # Training step - individual learning for each view
        model = classifier.fit(X_train_view, y_train_values)
        train_outputs = model.predict(X_train_view)
        test_outputs = model.predict(X_test_view)
        train_outputs_matrix.append(train_outputs)
        test_outputs_matrix.append(test_outputs)
       
	# Meta-learning steps
    train_outputs_matrix = np.array(train_outputs_matrix).T
    test_outputs_matrix = np.array(test_outputs_matrix).T

    assert train_outputs_matrix.shape[0] == X_train.shape[0]
    assert test_outputs_matrix.shape[0] == X_test.shape[0]

    meta_model = meta_classifier.fit(train_outputs_matrix, y_train_values)
    meta_learning_outputs = meta_model.predict(test_outputs_matrix)

    meta_learning_accuracy = accuracy_score(y_test_values, meta_learning_outputs)

    return meta_learning_accuracy


# Determinação de voto majoritário dentre uma lista de saídas preditivas
def majorityVoteAggregation(X_train, X_test, y_train, y_test, decoded_splits, classifier):
    # Auxiliar data structures
    test_outputs_matrix = []
    
    # For each view
    for key in decoded_splits.keys():

        columns = decoded_splits[key]
        X_train_view = X_train[columns].values
        X_test_view = X_test[columns].values
        
        y_train_values = y_train.values.ravel()
        y_test_values = y_test.values.ravel() 
        
        
        # Training step - individual learning for each view
        model = classifier.fit(X_train_view, y_train_values)
        test_outputs = model.predict(X_test_view)
        test_outputs_matrix.append(test_outputs)
       
    # Aggregation Step
    test_outputs_matrix = np.array(test_outputs_matrix).T

    maj_vote_results = []
    for instance_prediction in test_outputs_matrix:
        maj_vote_results.append(majorityVote(instance_prediction))
    
    maj_vote_accuracy = accuracy_score(y_test_values, maj_vote_results)

    return maj_vote_accuracy

# Determinação de voto majoritário dentre uma lista de saídas preditivas
def majorityVote(predictions):
    # Count occurrences of each prediction
    vote_count = Counter(predictions)
    
    # Find the maximum count
    max_count = max(vote_count.values())
    
    # Get predictions with maximum count (in case of ties)
    majority_votes = [prediction for prediction, count in vote_count.items() if count == max_count]
    
    # Return one of the tied predictions randomly
    return random.choice(majority_votes)

# Calcula a quantidade de instâncias que são fáceis (abaixo de um limiar) em pelo menos uma visão
def easyInstancesCount(IH_series:list, alpha:float):
    
    easy_instances_mapping = np.array(IH_series) <= alpha

    easy_in_one_or_more_views = np.sum(easy_instances_mapping, axis = 0) > 0

    return np.sum(easy_in_one_or_more_views)

# =============================================================================
# 
# =============================================================================

def minimumTestKDN(solution: list, n_views, X_train, y_train, X_test, y_test, classifier):
    # Importante: é presumido que dataset e target_variable sejam pandas dataframes aqui
    # solution: estrutura de solução
    decoded_splits = solutionDecoder(solution, n_views)

    # Caso alguma visão esteja faltando:
    if not hasAllViews(decoded_splits):
        return [1 for item in range(len(X_test))] # Valor arbitrariamente grande

    #return kDN_series[0]
    _, minimum_test_kdn = faramarzLearning(X_train, X_test, y_train, y_test, decoded_splits, classifier)
    return minimum_test_kdn

def minimumTrainKDN(solution:list, n_views: int, dataset, target_variable):
    #print(type(target_variable))
    target_variable_values = target_variable.values.ravel()
    solution_decoded = solutionDecoder(solution, n_views)
    
    # Caso alguma visão esteja faltando:
    if not hasAllViews(solution_decoded):
        return [1 for item in range(len(target_variable_values))] # Valor arbitrariamente grande
        
    kDN_series = kdnPerView(solution, n_views, dataset, target_variable_values)

    return np.min(kDN_series, axis = 0)
    #return easyInstancesCount(kDN_series, alpha)

# How many elements from list_1 are greatest than the corresponding element in list_2
def calculateSurpassing(list_1,list_2):
    assert len(list_1) == len(list_2)
    boolean_vector = np.array(list_1) > np.array(list_2)
    return np.sum(boolean_vector)/len(boolean_vector)

# In how many views each instance is considered to be easy in test
def hardnessProfileTrain(solution: list, n_views: int, dataset, target_variable, alpha:float):
    # Caso alguma visão esteja faltando:
    #if not checkFeasibility(solution, n_views):
    #    return 0 # Valor arbitrariamente pequeno 

    target_variable_values = target_variable.values.ravel()
    
    kdn_per_view = kdnPerView(solution, n_views, dataset, target_variable_values)
    easy_instances_mapping = np.array(kdn_per_view) <= alpha
    how_many_easy = np.sum(easy_instances_mapping, axis = 0)
    hardness_profile = {}
    for item in how_many_easy:
        if not item in hardness_profile:
            hardness_profile[item] = 1
        else:
            hardness_profile[item] += 1
    hardness_profile = dict(sorted(hardness_profile.items()))
    return hardness_profile

# In how many views each instance is considered to be easy in training
def hardnessProfileTest(solution: list, n_views: int, X_train, y_train, X_test, alpha:float):
    # Caso alguma visão esteja faltando:
    #if not checkFeasibility(solution, n_views):
    #    return 0 # Valor arbitrariamente pequeno 

    y_train_values = y_train.values.ravel()

    decoded_splits = solutionDecoder(solution, n_views)
    
    query_kDN_per_view = []

    # For each view
    for key in decoded_splits.keys():

        columns = decoded_splits[key]
        X_train_view = X_train[columns].values
        X_test_view = X_test[columns].values
        
        y_train_values = y_train.values.ravel()
        # Tem a desvantagem de ter que elencar a variável alvo como 'tgt' 
        # print(data_to_extract.head())
        query_estimate_kDN = querySamplekDN(X_train_view, y_train_values, 7, X_test_view)
        query_estimate_kDN = np.round(query_estimate_kDN,2)
        # tem que ter uma variável "dummy" pra receber o ssegundo retorno de kdn_score
        
        query_kDN_per_view.append(query_estimate_kDN)

    easy_instances_mapping = np.array(query_kDN_per_view) <= alpha
    how_many_easy = np.sum(easy_instances_mapping, axis = 0)
    hardness_profile = {}
    for item in how_many_easy:
        if not item in hardness_profile:
            hardness_profile[item] = 1
        else:
            hardness_profile[item] += 1
    hardness_profile = dict(sorted(hardness_profile.items()))
    return hardness_profile


# =============================================================================
# 
# =============================================================================

# Initialize Solutions and check if they are feasible
def initializeIndividual(n_genes: int, n_views: int):
    flag_feasible = False
    
    while not flag_feasible:
        solution = [random.choice(range(n_views)) for gene in range(n_genes)]
        flag_feasible = checkFeasibility(solution, n_views)
    
    solution = integerReorder(solution)
    return solution

# Função de mutação
def mutate(individual: list, 
           probability: float, 
           n_views: int):
    # This method is problem-dependent, since mutation dynamics vary with solution structures
    for item in range(len(individual)):
        if random.random() < probability:
            flag_changed = False
            while not flag_changed:
                new_gene = random.choice(range(n_views))
                if new_gene != individual[item]:
                    individual[item] = new_gene
                    flag_changed = True
    return individual

def creep_mutation(vector, mutation_rate=0.1):
    vector = np.array(vector)
    direction_vector =  np.zeros(len(vector))

    for _ in range(len(vector)):
        if random.random() < mutation_rate:
            direction_vector[_] = np.random.choice([-1, 1])
    
    # Create a copy of the vector to perform mutations
    mutated_vector = np.array(vector.copy())

    upper_limit = np.max(mutated_vector)
    lower_limit = np.min(mutated_vector) 

    flag_no_more_carryovers = False

    # Apply creep mutation
    while not flag_no_more_carryovers:

        mutated_vector = mutated_vector + direction_vector
        flag_no_more_carryovers = True
        direction_vector =  np.zeros(len(vector))
        if mutated_vector[0] > upper_limit:
            mutated_vector[0] = lower_limit
        if mutated_vector[0] < lower_limit:
            mutated_vector[0] = upper_limit
        
        for index in range(1, len(mutated_vector)):
            # Verifica as transmissões de mutação (não pode ocorrer um elemento ser maior que UL ou menor que LL ao mesmo tempo!)
            if mutated_vector[index] > upper_limit:
                mutated_vector[index] = lower_limit
                direction_vector[index-1] = 1
                flag_no_more_carryovers = False
            elif mutated_vector[index] < lower_limit:
                mutated_vector[index] = upper_limit
                direction_vector[index-1] = -1
                flag_no_more_carryovers = False
    
    # Change elements for better display
    mutated_vector = [int(item) for item in mutated_vector]
    
    return mutated_vector

# Função de operação de Crossover de múltiplos pontos
def crossover(parent1: list,
              parent2: list,
             number_of_points: int,
             probability: float):
    child1, child2 = parent1.copy(), parent2.copy()
    if random.random() < probability:
        # Two-point crossover
        assert number_of_points > 0
        crossover_points = random.sample(range(1,len(parent1)-2),number_of_points)
        crossover_points.sort()
        #print(crossover_points)

        # Primeiro crossover (no ponto de índice zero):
        child1 = parent1[:crossover_points[0]] + parent2[crossover_points[0]:]
        child2 = parent2[:crossover_points[0]] + parent1[crossover_points[0]:]
        
        for index in range(1, len(crossover_points)):
            child1, child2 = child1[:crossover_points[index]] + child2[crossover_points[index]:], child2[:crossover_points[index]] + child1[crossover_points[index]:]   
    return [child1, child2]

# Função de maximização dentro do algoritmo genético
def selection_maximize(population: list, 
                       scores: list, 
                       samples_amount:int = 2):
    random_individual_index = random.randint(0,len(population)-1)
    for opponent_index in random.sample(range(len(population)),samples_amount):
        #print(opponent, '', random_individual)
        if scores[opponent_index] > scores[random_individual_index]:
            random_individual_index = opponent_index
    return population[random_individual_index]


# Função de minimização dentro do algoritmo genético
def selection_minimize(population: list, 
                       scores: list, 
                       samples_amount:int = 2):
    random_individual_index = random.randint(0,len(population)-1)
    for opponent_index in random.sample(range(len(population)),samples_amount):
        #print(opponent, '', random_individual)
        if scores[opponent_index] < scores[random_individual_index]:
            random_individual_index = opponent_index
    return population[random_individual_index]


def initializePopulation(random_individual, population_size, mutation_rate, n_views):
	population = []
	for _ in range(population_size):
		flag_feasible = False
		while not flag_feasible:
			new_individual = random_individual.copy()
			new_individual = creep_mutation(new_individual, mutation_rate)
			#print("Flag Feasible check")
			flag_feasible = checkFeasibility(new_individual, n_views)
		population.append(new_individual)
	return population


def scaleTrainValidation(X_train_original, y_train_original, train_index, validation_index):
    # Determining the actual test set and the validation set
    X_train = X_train_original.iloc[train_index]
    y_train = y_train_original.iloc[train_index]
        
    X_validation = X_train_original.iloc[validation_index]
    y_validation = y_train_original.iloc[validation_index]
                    
    scaler_train_validation = StandardScaler()
    scaler_train_validation.fit(X_train)
    X_train_scaled = pd.DataFrame(scaler_train_validation.transform(X_train))
    X_validation_scaled = pd.DataFrame(scaler_train_validation.transform(X_validation))

    # Transforming dataframes into 1-dimensional arrays
    #y_validation_values = y_validation.values.ravel()
    #y_train_values = y_train.values.ravel()
    
    return X_train_scaled, X_validation_scaled, y_train, y_validation

def find_two_greatest_indexes(numbers):
    if len(numbers) < 2:
        return "List must contain at least two numbers"

    max1_index = 0
    max2_index = 1

    # Flip indexes if list[0] < list[1] (1 should come before 0)
    if numbers[max1_index] < numbers[max2_index]:
        max1_index, max2_index = max2_index, max1_index
    
    for i in range(2, len(numbers)):
        if numbers[i] > numbers[max1_index]:
            max2_index = max1_index
            max1_index = i
        elif numbers[i] > numbers[max2_index]:
            max2_index = i
    return max1_index, max2_index

def find_two_lowest_indexes(numbers):
    if len(numbers) < 2:
        return "List must contain at least two numbers"

    max1_index = 0
    max2_index = 1

    # Flip indexes if list[0] > list[1] (1 should after 0)
    if numbers[max1_index] > numbers[max2_index]:
        max1_index, max2_index = max2_index, max1_index
    
    for i in range(2, len(numbers)):
        if numbers[i] < numbers[max1_index]:
            max2_index = max1_index
            max1_index = i
        elif numbers[i] < numbers[max2_index]:
            max2_index = i
    return max1_index, max2_index

# =============================================================================
# 
# =============================================================================

# Algoritmo Genético - Otimizando para Acurácia no dataset de validação
# Contém etapa de elitismo
def geneticAlgorithmWithValidation2(first_solution:list,
                                   n_views:int,
                     pop_size: int,
                     n_generations: int,
                     prob_crossover: float,
                     prob_mutation: float,
                     first_gen_mutation: float,
                     setting: str,
                     X_train_original,
                     y_train_original,
                     classifier,
                    number_of_points: int,
                    random_shuffle_state: int):
        
        mean_scores = []
        max_scores = []
        std_scores = []
        mean_rand_scores = []
        std_rand_scores = []
    
        # Construção das primeiras gerações
        population = initializePopulation(first_solution, pop_size, first_gen_mutation, n_views)
        #population = [initializeIndividual(n_genes, n_views) for item in range(pop_size)]
        
        
        """
        first_strat_shuffle_split = StratifiedShuffleSplit(n_splits=1, test_size=0.3,random_state=random_shuffle_state)
        
        for _, (train_index, validation_index) in enumerate(first_strat_shuffle_split.split(X_train_original, y_train_original)):
            # Precisa fazer uma primeira atribuição de função objetivo antes de começar as gerações
            X_train_scaled, X_validation_scaled, y_train, y_validation = scaleTrainValidation(X_train_original, y_train_original, train_index, validation_index)
            scores = [fitnessFunction(individual, n_views, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population]
        """
        
        #print("Population initialized")
        
        # Initialize first best score variables 
        if setting == 'minimize':
            best_individual, best_score = population[0], 1000

        elif setting == 'maximize':
            best_individual, best_score = population[0], -1000
        

        # Determining the validation set (This is important to prevent overfitting)
        # This is generated for each AG generation
        strat_shuffle_split = StratifiedShuffleSplit(n_splits=n_generations, test_size=0.3,random_state=random_shuffle_state)


        for generation, (train_index, validation_index) in enumerate(strat_shuffle_split.split(X_train_original, y_train_original)):
            print("Generation %d ----------------------------------------------" % generation)
            
            # Determining the actual test set and the validation set
            #print("Validation index", validation_index)
            X_train_scaled, X_validation_scaled, y_train, y_validation = scaleTrainValidation(X_train_original, y_train_original, train_index, validation_index)

            # Transforming dataframes into 1-dimensional arrays
            #y_validation_values = y_validation.values.ravel()
            #y_train_values = y_train.values.ravel()
            
            # Calculating fitnesses
            scores = [fitnessFunction(individual, n_views, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population]
            # TOME CUIDADO: Os fitnesses da nova geração terão que ser diferentes, 
            # porque os conjuntos de treino e validação são diferentes do que eram na geração anterior!!!!
            
            #print(scores)

            simple_rand = 0
            quadratic_rand = 0

            for combination in itertools.combinations(population, 2):
                solution_A, solution_B = list(combination)
                rand_index = rand_score(solution_A, solution_B)
                simple_rand += rand_index
                quadratic_rand += rand_index**2

            combinations_size = scipy.special.comb(pop_size,2)
            
            mean_rand = simple_rand/combinations_size
            std_rand = np.sqrt(quadratic_rand/combinations_size - (simple_rand/combinations_size)**2)
            mean_rand_scores.append(round(mean_rand,3))
            std_rand_scores.append(round(std_rand,4))
            
            # Statistics steps - for monitoring purposes
            print("Mean Score:", round(np.mean(scores),3))
            print("Max Score: ", round(np.max(scores),3))
            print("Std Score: ", round(np.std(scores),4))
            mean_scores.append(float(round(np.mean(scores),3)))
            max_scores.append(float(round(np.max(scores),3)))
            std_scores.append(float(round(np.std(scores),4)))

            
            # Searching for all-time best among the newly found solutions:
            for individual_index in range(pop_size):

                if setting == 'minimize':
                    if scores[individual_index] < best_score:
                        best_individual = population[individual_index]
                        best_score = scores[individual_index]
                        print("Generation %d, new best = %.3f" % (generation,
                        best_score))

                elif setting == 'maximize':
                    if scores[individual_index] > best_score:
                        best_individual = population[individual_index]
                        best_score = scores[individual_index]
                        print("Generation %d, new best = %.3f" % (generation, 
                        best_score))

                else:
                    raise ValueError("You should either input 'maximize' or 'minimize' for argument 'setting'")

            """
            # Tournament step (competition or selection)
            if setting == 'minimize':
                selected = [selection_minimize(population,scores) for _ in range(pop_size)]
                
            elif setting == 'maximize':
                selected = [selection_maximize(population,scores) for _ in range(pop_size)]
            """
            
            # Elitism step - always the two better-performing individuals
            # Tournament step (competition or selection)
            if setting == 'minimize':
                elite_1, elite_2 = find_two_lowest_indexes(scores)
                selected = [selection_minimize(population,scores) for _ in range(pop_size)]
                
            elif setting == 'maximize':
                elite_1, elite_2 = find_two_greatest_indexes(scores) 
                selected = [selection_maximize(population,scores) for _ in range(pop_size)]
            
            print("Elite individuals: ", elite_1, elite_2)
            print("With values: ", round(scores[elite_1],3), round(scores[elite_2],3))
            
            
            offspring = []
            offspring.append(population[elite_1])
            offspring.append(population[elite_2])

            # Offspring step
            if generation < n_generations-1: # Only if it is not the final generation
                while len(offspring) < len (population):
                    #print(len(offspring))
                    parent_index_1, parent_index_2 = random.sample(range(len(population)),2)
                    [parent1, parent2] = selected[parent_index_1], selected[parent_index_2]
                    for child in crossover(parent1, parent2, number_of_points, prob_crossover):
                        # While generating offspring, mutate each individual with a probability
                        child = creep_mutation(child, prob_mutation)
                        offspring.append(child)
                #print(offspring)
                #print("------------------")
                population = offspring
                #print(population)
            #print("after crsosover and mutation")
            #print([fitnessFunction(individual, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population])
    
        return best_individual, best_score, mean_scores, max_scores, std_scores, population, mean_rand_scores, std_rand_scores



# AG com reordenação de soluções antes da etapa de Crossover

# Algoritmo Genético - Otimizando para Acurácia no dataset de validação
def geneticAlgorithmWithValidation3(first_solution:list,
                                   n_views:int,
                     pop_size: int,
                     n_generations: int,
                     prob_crossover: float,
                     prob_mutation: float,
                     first_gen_mutation: float,
                     setting: str,
                     X_train_original,
                     y_train_original,
                     classifier,
                    number_of_points: int,
                    random_shuffle_state: int):
                        
        
        
        mean_scores = []
        max_scores = []
        std_scores = []
        mean_rand_scores = []
        std_rand_scores = []
    
        # Construção das primeiras gerações
        population = initializePopulation(first_solution, pop_size, first_gen_mutation, n_views)
        #population = [initializeIndividual(n_genes, n_views) for item in range(pop_size)]
        
        
        """
        first_strat_shuffle_split = StratifiedShuffleSplit(n_splits=1, test_size=0.3,random_state=random_shuffle_state)
        
        for _, (train_index, validation_index) in enumerate(first_strat_shuffle_split.split(X_train_original, y_train_original)):
            # Precisa fazer uma primeira atribuição de função objetivo antes de começar as gerações
            X_train_scaled, X_validation_scaled, y_train, y_validation = scaleTrainValidation(X_train_original, y_train_original, train_index, validation_index)
            scores = [fitnessFunction(individual, n_views, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population]
        """
        
        #print("Population initialized")
        
        # Initialize first best score variables 
        if setting == 'minimize':
            best_individual, best_score = population[0], 1000

        elif setting == 'maximize':
            best_individual, best_score = population[0], -1000
        

        # Determining the validation set (This is important to prevent overfitting)
        # This is generated for each AG generation
        strat_shuffle_split = StratifiedShuffleSplit(n_splits=n_generations, test_size=0.3,random_state=random_shuffle_state)


        for generation, (train_index, validation_index) in enumerate(strat_shuffle_split.split(X_train_original, y_train_original)):
            print("Generation %d ----------------------------------------------" % generation)
            
            # Determining the actual test set and the validation set
            #print("Validation index", validation_index)
            X_train_scaled, X_validation_scaled, y_train, y_validation = scaleTrainValidation(X_train_original, y_train_original, train_index, validation_index)

            # Transforming dataframes into 1-dimensional arrays
            #y_validation_values = y_validation.values.ravel()
            #y_train_values = y_train.values.ravel()
            
            # Calculating fitnesses
            scores = [fitnessFunction(individual, n_views, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population]
            # TOME CUIDADO: Os fitnesses da nova geração terão que ser diferentes, 
            # porque os conjuntos de treino e validação são diferentes do que eram na geração anterior!!!!
            
            #print(scores)

            simple_rand = 0
            quadratic_rand = 0

            for combination in itertools.combinations(population, 2):
                solution_A, solution_B = list(combination)
                rand_index = rand_score(solution_A, solution_B)
                simple_rand += rand_index
                quadratic_rand += rand_index**2

            combinations_size = scipy.special.comb(pop_size,2)
            
            mean_rand = simple_rand/combinations_size
            std_rand = np.sqrt(quadratic_rand/combinations_size - (simple_rand/combinations_size)**2)
            mean_rand_scores.append(round(mean_rand,3))
            std_rand_scores.append(round(std_rand,4))
            
            # Statistics steps - for monitoring purposes
            print("Mean Score:", round(np.mean(scores),3))
            print("Max Score: ", round(np.max(scores),3))
            print("Std Score: ", round(np.std(scores),4))
            mean_scores.append(float(round(np.mean(scores),3)))
            max_scores.append(float(round(np.max(scores),3)))
            std_scores.append(float(round(np.std(scores),4)))

            
            # Searching for all-time best among the newly found solutions:
            for individual_index in range(pop_size):

                if setting == 'minimize':
                    if scores[individual_index] < best_score:
                        best_individual = population[individual_index]
                        best_score = scores[individual_index]
                        print("Generation %d, new best = %.3f" % (generation,
                        best_score))

                elif setting == 'maximize':
                    if scores[individual_index] > best_score:
                        best_individual = population[individual_index]
                        best_score = scores[individual_index]
                        print("Generation %d, new best = %.3f" % (generation, 
                        best_score))

                else:
                    raise ValueError("You should either input 'maximize' or 'minimize' for argument 'setting'")

            """
            # Tournament step (competition or selection)
            if setting == 'minimize':
                selected = [selection_minimize(population,scores) for _ in range(pop_size)]
                
            elif setting == 'maximize':
                selected = [selection_maximize(population,scores) for _ in range(pop_size)]
            """
            
            # Elitism step - always the two better-performing individuals
            # Tournament step (competition or selection)
            if setting == 'minimize':
                elite_1, elite_2 = find_two_lowest_indexes(scores)
                selected = [selection_minimize(population,scores) for _ in range(pop_size)]
                
            elif setting == 'maximize':
                elite_1, elite_2 = find_two_greatest_indexes(scores) 
                selected = [selection_maximize(population,scores) for _ in range(pop_size)]
            
            print("Elite individuals: ", elite_1, elite_2)
            print("With values: ", round(scores[elite_1],3), round(scores[elite_2],3))
            
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     
            offspring = []
            offspring.append(population[elite_1])
            offspring.append(population[elite_2])

            # REORDENAÇÃO DE SOLUÇÕES
            population = [integerReorder(solution) for solution in population]

            # Offspring step
            if generation < n_generations-1: # Only if it is not the final generation
                while len(offspring) < len (population):
                    #print(len(offspring))
                    parent_index_1, parent_index_2 = random.sample(range(len(population)),2)
                    [parent1, parent2] = selected[parent_index_1], selected[parent_index_2]
                    for child in crossover(parent1, parent2, number_of_points, prob_crossover):
                        # While generating offspring, mutate each individual with a probability
                        child = creep_mutation(child, prob_mutation)
                        offspring.append(child)
                #print(offspring)
                #print("------------------")
                population = offspring
                #print(population)
            #print("after crsosover and mutation")
            #print([fitnessFunction(individual, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population])
    
        return best_individual, best_score, mean_scores, max_scores, std_scores, population, mean_rand_scores, std_rand_scores



# Algortimo Genético - Otimizando para instâncias fáceis
def geneticAlgorithm(first_solution:list, 
                     alpha:int,
                     n_views: int,
                     pop_size: int,
                     n_generations: int,
                     prob_crossover: float,
                     prob_mutation: float,
                     setting: str,
                     X_train_original,
                     y_train_original,
                    number_of_points: int):
                        
        
        
        mean_scores = []
        max_scores = []
        std_scores = []
    
        # Construção das primeiras gerações
        population = initializePopulation(first_solution, pop_size, prob_mutation, n_views)
        #population = [initializeIndividual(n_genes, n_views) for item in range(pop_size)]
        
        
        """
        first_strat_shuffle_split = StratifiedShuffleSplit(n_splits=1, test_size=0.3,random_state=random_shuffle_state)
        
        for _, (train_index, validation_index) in enumerate(first_strat_shuffle_split.split(X_train_original, y_train_original)):
            # Precisa fazer uma primeira atribuição de função objetivo antes de começar as gerações
            X_train_scaled, X_validation_scaled, y_train, y_validation = scaleTrainValidation(X_train_original, y_train_original, train_index, validation_index)
            scores = [fitnessFunction(individual, n_views, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population]
        """
        
        #print("Population initialized")
        
        # Initialize first best score variables 
        if setting == 'minimize':
            best_individual, best_score = population[0], 1000

        elif setting == 'maximize':
            best_individual, best_score = population[0], -1000
        

        # Determining the validation set (This is important to prevent overfitting)
        # This is generated for each AG generation
        #strat_shuffle_split = StratifiedShuffleSplit(n_splits=n_generations, test_size=0.3,random_state=random_shuffle_state)


        for generation in range(n_generations):
            print("Generation %d ----------------------------------------------" % generation)
            
            # Determining the actual test set and the validation set
            #print("Validation index", validation_index)
            #X_train_scaled, X_validation_scaled, y_train, y_validation = scaleTrainValidation(X_train_original, y_train_original, train_index, validation_index)

            # Transforming dataframes into 1-dimensional arrays
            #y_validation_values = y_validation.values.ravel()
            #y_train_values = y_train.values.ravel()
            
            # Calculating fitnesses
            scores = [oldFitnessFunction(individual, n_views, X_train_original, y_train_original, alpha) for individual in population]
            # TOME CUIDADO: Os fitnesses da nova geração terão que ser diferentes, 
            # porque os conjuntos de treino e validação são diferentes do que eram na geração anterior!!!!
            
            #print(scores)
            
            # Statistics steps - for monitoring purposes
            print("Mean Score:", round(np.mean(scores),3))
            print("Max Score: ", round(np.max(scores),3))
            print("Std Score: ", round(np.std(scores),4))
            mean_scores.append(float(round(np.mean(scores),3)))
            max_scores.append(float(round(np.max(scores),3)))
            std_scores.append(float(round(np.std(scores),4)))
            
            # Searching for all-time best among the newly found solutions:
            for individual_index in range(pop_size):

                if setting == 'minimize':
                    if scores[individual_index] < best_score:
                        best_individual = population[individual_index]
                        best_score = scores[individual_index]
                        print("Generation %d, new best = %.3f" % (generation,
                        best_score))

                elif setting == 'maximize':
                    if scores[individual_index] > best_score:
                        best_individual = population[individual_index]
                        best_score = scores[individual_index]
                        print("Generation %d, new best = %.3f" % (generation, 
                        best_score))

                else:
                    raise ValueError("You should either input 'maximize' or 'minimize' for argument 'setting'")

            """
            # Tournament step (competition or selection)
            if setting == 'minimize':
                selected = [selection_minimize(population,scores) for _ in range(pop_size)]
                
            elif setting == 'maximize':
                selected = [selection_maximize(population,scores) for _ in range(pop_size)]
            """
            
            # Elitism step - always the two better-performing individuals
            # Tournament step (competition or selection)
            if setting == 'minimize':
                elite_1, elite_2 = find_two_lowest_indexes(scores)
                selected = [selection_minimize(population,scores) for _ in range(pop_size)]
                
            elif setting == 'maximize':
                elite_1, elite_2 = find_two_greatest_indexes(scores) 
                selected = [selection_maximize(population,scores) for _ in range(pop_size)]
            
            print("Elite individuals: ", elite_1, elite_2)
            print("With values: ", round(scores[elite_1],3), round(scores[elite_2],3))
            
            
            offspring = []
            offspring.append(population[elite_1])
            offspring.append(population[elite_2])

            # Offspring step
            if generation < n_generations-1: # Only if it is not the final generation
                while len(offspring) < len (population):
                    #print(len(offspring))
                    parent_index_1, parent_index_2 = random.sample(range(len(population)),2)
                    [parent1, parent2] = selected[parent_index_1], selected[parent_index_2]
                    for child in crossover(parent1, parent2, number_of_points, prob_crossover):
                        # While generating offspring, mutate each individual with a probability
                        child = creep_mutation(child, prob_mutation)
                        offspring.append(child)
                #print(offspring)
                #print("------------------")
                population = offspring
                #print(population)
            #print("after crsosover and mutation")
            #print([fitnessFunction(individual, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population])
    
        return best_individual, best_score, mean_scores, max_scores, std_scores, population


# Algoritmo Genético - Otimizando para Acurácia no dataset de validação - Com reordenação e avaliação de soluções inviáveis
# O último retorno da função é o monitoramento da quantidade de soluções inviáveis no decorrer do algoritmo
def geneticAlgorithmWithValidation4(first_solution:list,
                                   n_views:int,
                     pop_size: int,
                     n_generations: int,
                     prob_crossover: float,
                     prob_mutation: float,
                     first_gen_mutation: float,
                     setting: str,
                     X_train_original,
                     y_train_original,
                     classifier,
                    number_of_points: int,
                    random_shuffle_state: int):
        
        mean_scores = []
        max_scores = []
        std_scores = []
        mean_rand_scores = []
        std_rand_scores = []
        amount_unfeasible = []
    
        # Construção das primeiras gerações
        population = initializePopulation(first_solution, pop_size, first_gen_mutation, n_views)
        #population = [initializeIndividual(n_genes, n_views) for item in range(pop_size)]
        
        
        
        """
        first_strat_shuffle_split = StratifiedShuffleSplit(n_splits=1, test_size=0.3,random_state=random_shuffle_state)
        
        for _, (train_index, validation_index) in enumerate(first_strat_shuffle_split.split(X_train_original, y_train_original)):
            # Precisa fazer uma primeira atribuição de função objetivo antes de começar as gerações
            X_train_scaled, X_validation_scaled, y_train, y_validation = scaleTrainValidation(X_train_original, y_train_original, train_index, validation_index)
            scores = [fitnessFunction(individual, n_views, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population]
        """
        
        #print("Population initialized")
        
        # Initialize first best score variables 
        if setting == 'minimize':
            best_individual, best_score = population[0], 1000

        elif setting == 'maximize':
            best_individual, best_score = population[0], -1000
        

        # Determining the validation set (This is important to prevent overfitting)
        # This is generated for each AG generation
        strat_shuffle_split = StratifiedShuffleSplit(n_splits=n_generations, test_size=0.3,random_state=random_shuffle_state)


        for generation, (train_index, validation_index) in enumerate(strat_shuffle_split.split(X_train_original, y_train_original)):
            print("Generation %d ----------------------------------------------" % generation)
            
            # Determining the actual test set and the validation set
            #print("Validation index", validation_index)
            X_train_scaled, X_validation_scaled, y_train, y_validation = scaleTrainValidation(X_train_original, y_train_original, train_index, validation_index)

            # Transforming dataframes into 1-dimensional arrays
            #y_validation_values = y_validation.values.ravel()
            #y_train_values = y_train.values.ravel()
            
            # Calculating fitnesses
            scores = [fitnessFunction(individual, n_views, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population]
            # TOME CUIDADO: Os fitnesses da nova geração terão que ser diferentes, 
            # porque os conjuntos de treino e validação são diferentes do que eram na geração anterior!!!!
            
            # Quantidade percentual de soluções inviáveis
            amount_unfeasible.append(sum(score == 0 for score in scores))
            #print("--------------------")
            #print("Unfeasible solutions: ", sum(score == 0 for score in scores)/len(scores))
            #print(scores)
            #print("--------------------")

            #print(scores)

            simple_rand = 0
            quadratic_rand = 0


            for combination in itertools.combinations(population, 2):
                solution_A, solution_B = list(combination)
                rand_index = rand_score(solution_A, solution_B)
                simple_rand += rand_index
                quadratic_rand += rand_index**2

            combinations_size = scipy.special.comb(pop_size,2)
            
            mean_rand = simple_rand/combinations_size
            std_rand = np.sqrt(quadratic_rand/combinations_size - (simple_rand/combinations_size)**2)
            mean_rand_scores.append(round(mean_rand,3))
            std_rand_scores.append(round(std_rand,4))
            
            # Statistics steps - for monitoring purposes
            print("Mean Score:", round(np.mean(scores),3))
            print("Max Score: ", round(np.max(scores),3))
            print("Std Score: ", round(np.std(scores),4))
            mean_scores.append(float(round(np.mean(scores),3)))
            max_scores.append(float(round(np.max(scores),3)))
            std_scores.append(float(round(np.std(scores),4)))

            
            # Searching for all-time best among the newly found solutions:
            for individual_index in range(pop_size):

                if setting == 'minimize':
                    if scores[individual_index] < best_score:
                        best_individual = population[individual_index]
                        best_score = scores[individual_index]
                        print("Generation %d, new best = %.3f" % (generation,
                        best_score))

                elif setting == 'maximize':
                    if scores[individual_index] > best_score:
                        best_individual = population[individual_index]
                        best_score = scores[individual_index]
                        print("Generation %d, new best = %.3f" % (generation, 
                        best_score))

                else:
                    raise ValueError("You should either input 'maximize' or 'minimize' for argument 'setting'")

            """
            # Tournament step (competition or selection)
            if setting == 'minimize':
                selected = [selection_minimize(population,scores) for _ in range(pop_size)]
                
            elif setting == 'maximize':
                selected = [selection_maximize(population,scores) for _ in range(pop_size)]
            """
            
            # Elitism step - always the two better-performing individuals
            # Tournament step (competition or selection)
            if setting == 'minimize':
                elite_1, elite_2 = find_two_lowest_indexes(scores)
                selected = [selection_minimize(population,scores) for _ in range(pop_size)]
                
            elif setting == 'maximize':
                elite_1, elite_2 = find_two_greatest_indexes(scores) 
                selected = [selection_maximize(population,scores) for _ in range(pop_size)]
            
            print("Elite individuals: ", elite_1, elite_2)
            print("With values: ", round(scores[elite_1],3), round(scores[elite_2],3))
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       
            offspring = []
            offspring.append(population[elite_1])
            offspring.append(population[elite_2])

            # REORDENAÇÃO DE SOLUÇÕES
            population = [integerReorder(solution) for solution in population]

            # Offspring step
            if generation < n_generations-1: # Only if it is not the final generation
                while len(offspring) < len (population):
                    #print(len(offspring))
                    parent_index_1, parent_index_2 = random.sample(range(len(population)),2)
                    [parent1, parent2] = selected[parent_index_1], selected[parent_index_2]
                    for child in crossover(parent1, parent2, number_of_points, prob_crossover):
                        # While generating offspring, mutate each individual with a probability
                        child = creep_mutation(child, prob_mutation)
                        offspring.append(child)
                #print(offspring)
                #print("------------------")
                population = offspring
                #print(population)
            #print("after crsosover and mutation")
            #print([fitnessFunction(individual, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population])
        
        return best_individual, best_score, mean_scores, max_scores, std_scores, population, mean_rand_scores, std_rand_scores, amount_unfeasible


# Construir um número de views elencando atributos aleatórios

# Para cada outro atributo, criar uma view nova que adiciona o atributo e fazer aprendizado nela

# Obviamente, fazer treino, validação e teste

# Para cada view "nova", anotar o incremento de acurácia (delta). A view que tiver o maior incremento vai ser aquela que vai receber o atributo novo

def optimalFeatureSetPartitioning(n_views:int,
                     X_train_original,
                     y_train_original,
                     classifier,
                    random_shuffle_state: int):
        
        mean_scores = []
        max_scores = []
        std_scores = []
        mean_rand_scores = []
        std_rand_scores = []

        # Construção de um número determinínstico de views, com amostragem aleatória:
    
        number_of_features = X_train_original.shape[1] # Número de colunas do dataset

        features = list(range(number_of_features))
        
        first_features = random.sample(features, n_views)

        remaining_features =  list(set(features) - set(first_features))
        random.shuffle(remaining_features)

        synthetic_views = {}
        for index, feature in enumerate(first_features):
            synthetic_views[index] = [feature]
       

        # Determining the validation set (This is important to prevent overfitting)
        # This is generated for each OFSP iteration
        strat_shuffle_split = StratifiedShuffleSplit(n_splits = len(remaining_features), test_size=0.3, random_state=random_shuffle_state)


        for generation, (train_index, validation_index) in enumerate(strat_shuffle_split.split(X_train_original, y_train_original)):
            #print("Generation %d ----------------------------------------------" % generation)

            if generation % 20 == 0:
                print("------------------------Currently at iteration ", generation)
            
            # Determining the actual test set and the validation set
            #print("Validation index", validation_index)
            X_train_scaled, X_validation_scaled, y_train, y_validation = scaleTrainValidation(X_train_original, y_train_original, train_index, validation_index)


            new_feature = remaining_features.pop()

            # Learning step before inserting new feature - since the validation set is shuffled, it needs to be done again

            y_train_values = y_train.values.ravel()
            y_validation_values = y_validation.values.ravel()

            accuracies_before_adding = np.zeros(n_views)

            for key in synthetic_views.keys():
                feature_set = synthetic_views[key]
                #dummy_view = {}
                X_train_view = X_train_scaled[feature_set].values
                X_validation_view = X_validation_scaled[feature_set].values

                model = classifier.fit(X_train_view, y_train_values)
                outputs_view = model.predict(X_validation_view)

                view_accuracy = accuracy_score(y_validation_values, outputs_view)

                accuracies_before_adding[key] = view_accuracy

            
            # Learning after adding the new feature
            accuracies_after_adding = np.zeros(n_views)

            for key in synthetic_views.keys():
                feature_set = synthetic_views[key]
                dummy_feature_set = feature_set.copy()

                # Adding the new feature
                dummy_feature_set.append(new_feature)
                X_train_view = X_train_scaled[dummy_feature_set].values
                X_validation_view = X_validation_scaled[dummy_feature_set].values

                model = classifier.fit(X_train_view, y_train_values)
                outputs_view = model.predict(X_validation_view)

                view_accuracy = accuracy_score(y_validation_values, outputs_view)

                accuracies_after_adding[key] = view_accuracy

            # Assessing the increase in accuracy (two np arrays)
            delta_accuracies = accuracies_after_adding - accuracies_before_adding

            # Assessing which view has the best accuracy increment
            view_to_increment = np.argmax(delta_accuracies)

            #print("Delta Accuracies in view", view_to_increment)
            #print(delta_accuracies)
#
            #print("------------------------------------------------------")
#
            #print(synthetic_views[view_to_increment])

            synthetic_views[view_to_increment].append(new_feature)

            #print(synthetic_views[view_to_increment])
#
            #print("------------------------------------------------------")

            # Se houver um valor máximo, escolha esse valor
            # Se houver mais de um valor máximo, escolha aleatoriamente uma view - ou use outro critério, como a view com menos atributos
            # (RESTRIÇÃO A CONSIDERAR) Se não houver nenhum valor positivo, não escolha o atributo
        
        synthetic_views = solutionEncoder(synthetic_views)

        synthetic_views = integerReorder(synthetic_views)
        
        return synthetic_views


# Algoritmo Genético - Otimizando para Acurácia no dataset de validação - Com reordenação e avaliação de soluções inviáveis
# O último retorno da função é o monitoramento da quantidade de soluções inviáveis no decorrer do algoritmo
# Algoritmo genético com critério de parada por número máximo de iterações sem melhoria
def geneticAlgorithmWithValidation5(first_solution:list,
                                   n_views:int,
                     pop_size: int,
                     n_generations: int,
                     n_generations_without_improv: int,
                     prob_crossover: float,
                     prob_mutation: float,
                     first_gen_mutation: float,
                     setting: str,
                     X_train_original,
                     y_train_original,
                     classifier,
                    number_of_points: int,
                    random_shuffle_state: int):
        
        mean_scores = []
        max_scores = []
        std_scores = []
        mean_rand_scores = []
        std_rand_scores = []
        amount_unfeasible = []
    
        # Construção das primeiras gerações
        population = initializePopulation(first_solution, pop_size, first_gen_mutation, n_views)
        #population = [initializeIndividual(n_genes, n_views) for item in range(pop_size)]     
        
        #print("Population initialized")
        
        # Initialize first best score variables 
        if setting == 'minimize':
            best_individual, best_score = population[0], 1000

        elif setting == 'maximize':
            best_individual, best_score = population[0], -1000
        
        last_improvement_generation = 0

        # Determining the validation set (This is important to prevent overfitting)
        # This is generated for each AG generation
        strat_shuffle_split = StratifiedShuffleSplit(n_splits=n_generations, test_size=0.3,random_state=random_shuffle_state)


        for generation, (train_index, validation_index) in enumerate(strat_shuffle_split.split(X_train_original, y_train_original)):
            print("Generation %d ----------------------------------------------" % generation)
            
            # Determining the actual test set and the validation set
            #print("Validation index", validation_index)
            X_train_scaled, X_validation_scaled, y_train, y_validation = scaleTrainValidation(X_train_original, y_train_original, train_index, validation_index)

            # Transforming dataframes into 1-dimensional arrays
            #y_validation_values = y_validation.values.ravel()
            #y_train_values = y_train.values.ravel()
            
            # Calculating fitnesses
            scores = [fitnessFunction(individual, n_views, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population]
            # TOME CUIDADO: Os fitnesses da nova geração terão que ser diferentes, 
            # porque os conjuntos de treino e validação são diferentes do que eram na geração anterior!!!!
            
            # Quantidade percentual de soluções inviáveis
            amount_unfeasible.append(sum(score == 0 for score in scores))
            #print("--------------------")
            #print("Unfeasible solutions: ", sum(score == 0 for score in scores)/len(scores))
            #print(scores)
            #print("--------------------")

            #print(scores)

            simple_rand = 0
            quadratic_rand = 0

            for combination in itertools.combinations(population, 2):
                solution_A, solution_B = list(combination)
                rand_index = rand_score(solution_A, solution_B)
                simple_rand += rand_index
                quadratic_rand += rand_index**2

            combinations_size = scipy.special.comb(pop_size,2)
            
            mean_rand = simple_rand/combinations_size
            std_rand = np.sqrt(quadratic_rand/combinations_size - (simple_rand/combinations_size)**2)
            mean_rand_scores.append(round(mean_rand,3))
            std_rand_scores.append(round(std_rand,4))
            
            # Statistics steps - for monitoring purposes
            print("Mean Score:", round(np.mean(scores),3))
            print("Max Score: ", round(np.max(scores),3))
            print("Std Score: ", round(np.std(scores),4))
            mean_scores.append(float(round(np.mean(scores),3)))
            max_scores.append(float(round(np.max(scores),3)))
            std_scores.append(float(round(np.std(scores),4)))

            
            # Searching for all-time best among the newly found solutions:
            for individual_index in range(pop_size):

                if setting == 'minimize':
                    if scores[individual_index] < best_score:
                        best_individual = population[individual_index]
                        best_score = scores[individual_index]
                        print("Generation %d, new best = %.3f" % (generation,
                        best_score))

                        last_improvement_generation = generation

                elif setting == 'maximize':
                    if scores[individual_index] > best_score:
                        best_individual = population[individual_index]
                        best_score = scores[individual_index]
                        print("Generation %d, new best = %.3f" % (generation, 
                        best_score))

                        last_improvement_generation = generation

                else:
                    raise ValueError("You should either input 'maximize' or 'minimize' for argument 'setting'")
                
            # REORDENAÇÃO DE SOLUÇÕES
            population = [integerReorder(solution) for solution in population]

            # Halting criteria - limit of iterations without solution improvement
            delta_improvement = generation - last_improvement_generation
            if delta_improvement > n_generations_without_improv:
                best_individual = integerReorder(best_individual)
                return best_individual, best_score, mean_scores, max_scores, std_scores, population, mean_rand_scores, std_rand_scores, amount_unfeasible
            
            # Elitism step - always the two better-performing individuals
            # Tournament step (competition or selection)
            if setting == 'minimize':
                elite_1, elite_2 = find_two_lowest_indexes(scores)
                selected = [selection_minimize(population,scores) for _ in range(pop_size)]
                
            elif setting == 'maximize':
                elite_1, elite_2 = find_two_greatest_indexes(scores) 
                selected = [selection_maximize(population,scores) for _ in range(pop_size)]
            
            print("Elite individuals: ", elite_1, elite_2)
            print("With values: ", round(scores[elite_1],3), round(scores[elite_2],3))
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       
            offspring = []
            offspring.append(population[elite_1])
            offspring.append(population[elite_2])


            # Offspring step
            if generation < n_generations-1: # Only if it is not the final generation
                while len(offspring) < len (population):
                    #print(len(offspring))
                    parent_index_1, parent_index_2 = random.sample(range(len(population)),2)
                    [parent1, parent2] = selected[parent_index_1], selected[parent_index_2]
                    for child in crossover(parent1, parent2, number_of_points, prob_crossover):
                        # While generating offspring, mutate each individual with a probability
                        child = creep_mutation(child, prob_mutation)
                        offspring.append(child)
                #print(offspring)
                #print("------------------")
                population = offspring
                #print(population)
            #print("after crsosover and mutation")
            #print([fitnessFunction(individual, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population])

        best_individual = integerReorder(best_individual)
        
        return best_individual, best_score, mean_scores, max_scores, std_scores, population, mean_rand_scores, std_rand_scores, amount_unfeasible

# Algoritmo Genético - Otimizando para Acurácia no dataset de validação - Com reordenação e avaliação de soluções inviáveis
# O último retorno da função é o monitoramento da quantidade de soluções inviáveis no decorrer do algoritmo
# Algoritmo genético com critério de parada por número máximo de iterações sem melhoria
def geneticAlgorithmWithValidationNoReorder(first_solution:list,
                                   n_views:int,
                     pop_size: int,
                     n_generations: int,
                     n_generations_without_improv: int,
                     prob_crossover: float,
                     prob_mutation: float,
                     first_gen_mutation: float,
                     setting: str,
                     X_train_original,
                     y_train_original,
                     classifier,
                    number_of_points: int,
                    random_shuffle_state: int):
        
        mean_scores = []
        max_scores = []
        std_scores = []
        mean_rand_scores = []
        std_rand_scores = []
        amount_unfeasible = []
    
        # Construção das primeiras gerações
        population = initializePopulation(first_solution, pop_size, first_gen_mutation, n_views)
        #population = [initializeIndividual(n_genes, n_views) for item in range(pop_size)]     
        
        #print("Population initialized")
        
        # Initialize first best score variables 
        if setting == 'minimize':
            best_individual, best_score = population[0], 1000

        elif setting == 'maximize':
            best_individual, best_score = population[0], -1000
        
        last_improvement_generation = 0

        # Determining the validation set (This is important to prevent overfitting)
        # This is generated for each AG generation
        strat_shuffle_split = StratifiedShuffleSplit(n_splits=n_generations, test_size=0.3,random_state=random_shuffle_state)


        for generation, (train_index, validation_index) in enumerate(strat_shuffle_split.split(X_train_original, y_train_original)):
            print("Generation %d ----------------------------------------------" % generation)
            
            # Determining the actual test set and the validation set
            #print("Validation index", validation_index)
            X_train_scaled, X_validation_scaled, y_train, y_validation = scaleTrainValidation(X_train_original, y_train_original, train_index, validation_index)

            # Transforming dataframes into 1-dimensional arrays
            #y_validation_values = y_validation.values.ravel()
            #y_train_values = y_train.values.ravel()
            
            # Calculating fitnesses
            scores = [fitnessFunction(individual, n_views, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population]
            # TOME CUIDADO: Os fitnesses da nova geração terão que ser diferentes, 
            # porque os conjuntos de treino e validação são diferentes do que eram na geração anterior!!!!
            
            # Quantidade percentual de soluções inviáveis
            amount_unfeasible.append(sum(score == 0 for score in scores))
            #print("--------------------")
            #print("Unfeasible solutions: ", sum(score == 0 for score in scores)/len(scores))
            #print(scores)
            #print("--------------------")

            #print(scores)

            simple_rand = 0
            quadratic_rand = 0

            for combination in itertools.combinations(population, 2):
                solution_A, solution_B = list(combination)
                rand_index = rand_score(solution_A, solution_B)
                simple_rand += rand_index
                quadratic_rand += rand_index**2

            combinations_size = scipy.special.comb(pop_size,2)
            
            mean_rand = simple_rand/combinations_size
            std_rand = np.sqrt(quadratic_rand/combinations_size - (simple_rand/combinations_size)**2)
            mean_rand_scores.append(round(mean_rand,3))
            std_rand_scores.append(round(std_rand,4))
            
            # Statistics steps - for monitoring purposes
            print("Mean Score:", round(np.mean(scores),3))
            print("Max Score: ", round(np.max(scores),3))
            print("Std Score: ", round(np.std(scores),4))
            mean_scores.append(float(round(np.mean(scores),3)))
            max_scores.append(float(round(np.max(scores),3)))
            std_scores.append(float(round(np.std(scores),4)))

            
            # Searching for all-time best among the newly found solutions:
            for individual_index in range(pop_size):

                if setting == 'minimize':
                    if scores[individual_index] < best_score:
                        best_individual = population[individual_index]
                        best_score = scores[individual_index]
                        print("Generation %d, new best = %.3f" % (generation,
                        best_score))

                        last_improvement_generation = generation

                elif setting == 'maximize':
                    if scores[individual_index] > best_score:
                        best_individual = population[individual_index]
                        best_score = scores[individual_index]
                        print("Generation %d, new best = %.3f" % (generation, 
                        best_score))

                        last_improvement_generation = generation

                else:
                    raise ValueError("You should either input 'maximize' or 'minimize' for argument 'setting'")
                
            ## REORDENAÇÃO DE SOLUÇÕES
            #population = [integerReorder(solution) for solution in population]

            # Halting criteria - limit of iterations without solution improvement
            delta_improvement = generation - last_improvement_generation
            if delta_improvement > n_generations_without_improv:
                best_individual = integerReorder(best_individual)
                return best_individual, best_score, mean_scores, max_scores, std_scores, population, mean_rand_scores, std_rand_scores, amount_unfeasible
            
            # Elitism step - always the two better-performing individuals
            # Tournament step (competition or selection)
            if setting == 'minimize':
                elite_1, elite_2 = find_two_lowest_indexes(scores)
                selected = [selection_minimize(population,scores) for _ in range(pop_size)]
                
            elif setting == 'maximize':
                elite_1, elite_2 = find_two_greatest_indexes(scores) 
                selected = [selection_maximize(population,scores) for _ in range(pop_size)]
            
            print("Elite individuals: ", elite_1, elite_2)
            print("With values: ", round(scores[elite_1],3), round(scores[elite_2],3))
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       
            offspring = []
            offspring.append(population[elite_1])
            offspring.append(population[elite_2])


            # Offspring step
            if generation < n_generations-1: # Only if it is not the final generation
                while len(offspring) < len (population):
                    #print(len(offspring))
                    parent_index_1, parent_index_2 = random.sample(range(len(population)),2)
                    [parent1, parent2] = selected[parent_index_1], selected[parent_index_2]
                    for child in crossover(parent1, parent2, number_of_points, prob_crossover):
                        # While generating offspring, mutate each individual with a probability
                        child = creep_mutation(child, prob_mutation)
                        offspring.append(child)
                #print(offspring)
                #print("------------------")
                population = offspring
                #print(population)
            #print("after crsosover and mutation")
            #print([fitnessFunction(individual, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population])

        best_individual = integerReorder(best_individual)
        
        return best_individual, best_score, mean_scores, max_scores, std_scores, population, mean_rand_scores, std_rand_scores, amount_unfeasible


# Algoritmo Genético - Otimizando para Acurácia no dataset de validação - Com reordenação e avaliação de soluções inviáveis
# O último retorno da função é o monitoramento da quantidade de soluções inviáveis no decorrer do algoritmo
# Algoritmo genético SEM critério de parada por número máximo de iterações sem melhoria
def geneticAlgorithmWithValidationHundredGenerations(first_solution:list,
                                   n_views:int,
                     pop_size: int,
                     n_generations: int,
                     prob_crossover: float,
                     prob_mutation: float,
                     first_gen_mutation: float,
                     setting: str,
                     X_train_original,
                     y_train_original,
                     classifier,
                    number_of_points: int,
                    random_shuffle_state: int):
        
        mean_scores = []
        max_scores = []
        std_scores = []
        mean_rand_scores = []
        std_rand_scores = []
        amount_unfeasible = []
    
        # Construção das primeiras gerações
        population = initializePopulation(first_solution, pop_size, first_gen_mutation, n_views)
        #population = [initializeIndividual(n_genes, n_views) for item in range(pop_size)]     
        
        #print("Population initialized")
        
        # Initialize first best score variables 
        if setting == 'minimize':
            best_individual, best_score = population[0], 1000

        elif setting == 'maximize':
            best_individual, best_score = population[0], -1000
        
        last_improvement_generation = 0

        # Determining the validation set (This is important to prevent overfitting)
        # This is generated for each AG generation
        strat_shuffle_split = StratifiedShuffleSplit(n_splits=n_generations, test_size=0.3,random_state=random_shuffle_state)


        for generation, (train_index, validation_index) in enumerate(strat_shuffle_split.split(X_train_original, y_train_original)):
            print("Generation %d ----------------------------------------------" % generation)
            
            # Determining the actual test set and the validation set
            #print("Validation index", validation_index)
            X_train_scaled, X_validation_scaled, y_train, y_validation = scaleTrainValidation(X_train_original, y_train_original, train_index, validation_index)

            # Transforming dataframes into 1-dimensional arrays
            #y_validation_values = y_validation.values.ravel()
            #y_train_values = y_train.values.ravel()
            
            # Calculating fitnesses
            scores = [fitnessFunction(individual, n_views, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population]
            # TOME CUIDADO: Os fitnesses da nova geração terão que ser diferentes, 
            # porque os conjuntos de treino e validação são diferentes do que eram na geração anterior!!!!
            
            # Quantidade percentual de soluções inviáveis
            amount_unfeasible.append(sum(score == 0 for score in scores))
            #print("--------------------")
            #print("Unfeasible solutions: ", sum(score == 0 for score in scores)/len(scores))
            #print(scores)
            #print("--------------------")

            #print(scores)

            simple_rand = 0
            quadratic_rand = 0

            for combination in itertools.combinations(population, 2):
                solution_A, solution_B = list(combination)
                rand_index = rand_score(solution_A, solution_B)
                simple_rand += rand_index
                quadratic_rand += rand_index**2

            combinations_size = scipy.special.comb(pop_size,2)
            
            mean_rand = simple_rand/combinations_size
            std_rand = np.sqrt(quadratic_rand/combinations_size - (simple_rand/combinations_size)**2)
            mean_rand_scores.append(round(mean_rand,3))
            std_rand_scores.append(round(std_rand,4))
            
            # Statistics steps - for monitoring purposes
            print("Mean Score:", round(np.mean(scores),3))
            print("Max Score: ", round(np.max(scores),3))
            print("Std Score: ", round(np.std(scores),4))
            mean_scores.append(float(round(np.mean(scores),3)))
            max_scores.append(float(round(np.max(scores),3)))
            std_scores.append(float(round(np.std(scores),4)))

            
            # Searching for all-time best among the newly found solutions:
            for individual_index in range(pop_size):

                if setting == 'minimize':
                    if scores[individual_index] < best_score:
                        best_individual = population[individual_index]
                        best_score = scores[individual_index]
                        print("Generation %d, new best = %.3f" % (generation,
                        best_score))

                        last_improvement_generation = generation

                elif setting == 'maximize':
                    if scores[individual_index] > best_score:
                        best_individual = population[individual_index]
                        best_score = scores[individual_index]
                        print("Generation %d, new best = %.3f" % (generation, 
                        best_score))

                        last_improvement_generation = generation

                else:
                    raise ValueError("You should either input 'maximize' or 'minimize' for argument 'setting'")
                
            # REORDENAÇÃO DE SOLUÇÕES
            population = [integerReorder(solution) for solution in population]

            ## Halting criteria - limit of iterations without solution improvement
            #delta_improvement = generation - last_improvement_generation
            #if delta_improvement > n_generations_without_improv:
            #    best_individual = integerReorder(best_individual)
            #    return best_individual, best_score, mean_scores, max_scores, std_scores, population, mean_rand_scores, std_rand_scores, amount_unfeasible
            
            # Elitism step - always the two better-performing individuals
            # Tournament step (competition or selection)
            if setting == 'minimize':
                elite_1, elite_2 = find_two_lowest_indexes(scores)
                selected = [selection_minimize(population,scores) for _ in range(pop_size)]
                
            elif setting == 'maximize':
                elite_1, elite_2 = find_two_greatest_indexes(scores) 
                selected = [selection_maximize(population,scores) for _ in range(pop_size)]
            
            print("Elite individuals: ", elite_1, elite_2)
            print("With values: ", round(scores[elite_1],3), round(scores[elite_2],3))
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       
            offspring = []
            offspring.append(population[elite_1])
            offspring.append(population[elite_2])


            # Offspring step
            if generation < n_generations-1: # Only if it is not the final generation
                while len(offspring) < len (population):
                    #print(len(offspring))
                    parent_index_1, parent_index_2 = random.sample(range(len(population)),2)
                    [parent1, parent2] = selected[parent_index_1], selected[parent_index_2]
                    for child in crossover(parent1, parent2, number_of_points, prob_crossover):
                        # While generating offspring, mutate each individual with a probability
                        child = creep_mutation(child, prob_mutation)
                        offspring.append(child)
                #print(offspring)
                #print("------------------")
                population = offspring
                #print(population)
            #print("after crsosover and mutation")
            #print([fitnessFunction(individual, X_train_scaled, y_train, X_validation_scaled, y_validation, classifier) for individual in population])

        best_individual = integerReorder(best_individual)
        
        return best_individual, best_score, mean_scores, max_scores, std_scores, population, mean_rand_scores, std_rand_scores, amount_unfeasible
