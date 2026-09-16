import random
import numpy as np
import os

import time

from hardnessFunctions import *
#from geneticFunctionsInteger import *
from fileUtilities import *

from geneticFunctionsInteger4 import *


from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from scipy.stats import wilcoxon
from sklearn.neighbors import KNeighborsClassifier

import csv

from joblib import Parallel, delayed

###############################

import warnings
warnings.filterwarnings("ignore")

import argparse
# Cria o parser
parser = argparse.ArgumentParser(description="Argparse to receive arguments for the AG execution")

#(folder, 
#filename,
#fold,
#fold_iteration,
#train_index_original, 
#test_index, 
#n_views)

from xgboost import XGBClassifier



#-------------------------------

def fitnessFunctionUnconstrainedComplete(solution: list, X_train, y_train, X_test, y_test, classifier):
    # Importante: é presumido que dataset e target_variable sejam pandas dataframes aqui
    # solution: estrutura de solução

    solution_n_views = countViews(solution)
    decoded_splits = solutionDecoder(solution, solution_n_views)
    #print(solution)
    #print("solution_n_views:", solution_n_views)

    ## Caso alguma visão esteja faltando:
    #if not hasAllViews(decoded_splits):
    #    print("UNFEASIBLE")
    #    return 0 # Valor arbitrariamente pequeno

    #return kDN_series[0]
    faramarz_accuracy_mean, faramarz_f1_mean, faramarz_accuracy_entropy, faramarz_f1_entropy = faramarzLearningComplete(X_train, X_test, y_train, y_test, decoded_splits, classifier)
    return faramarz_accuracy_mean, faramarz_f1_mean, faramarz_accuracy_entropy, faramarz_f1_entropy

# =============================================================================
# 
# =============================================================================

# Dynamic View Selection, using the mean of neighbors' kDN estimation as difficulty metric
def faramarzLearningComplete(X_train, X_test, y_train, y_test, decoded_splits, classifier):
    query_kDN_per_view = []
    outputs_per_view = []
    
    # For each view
    # Mean-Based kDN
    for key in decoded_splits.keys():

        columns = decoded_splits[key]
        X_train_view = X_train[columns].values
        X_test_view = X_test[columns].values
        
        y_train_values = y_train.values.ravel()
        y_test_values = y_test.values.ravel()
        query_estimate_kDN = querySamplekDN(X_train_view, y_train_values, 7, X_test_view, kDN_setting = "mean")
        query_estimate_kDN = np.round(query_estimate_kDN,3)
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

    
    faramarz_accuracy_mean = accuracy_score(y_test_values, dynamically_selected_outputs)
    
    faramarz_f1_mean  = f1_score(y_test_values, dynamically_selected_outputs, average='macro')

    # -------------------------------------------------

    query_kDN_per_view = []
    outputs_per_view = []

    # Entropy-Based kDN
    for key in decoded_splits.keys():

        columns = decoded_splits[key]
        X_train_view = X_train[columns].values
        X_test_view = X_test[columns].values
        
        y_train_values = y_train.values.ravel()
        y_test_values = y_test.values.ravel()
        query_estimate_kDN = querySamplekDN(X_train_view, y_train_values, 7, X_test_view, kDN_setting = "entropy")
        query_estimate_kDN = np.round(query_estimate_kDN,3)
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

    faramarz_accuracy_entropy = accuracy_score(y_test_values, dynamically_selected_outputs)
    
    faramarz_f1_entropy  = f1_score(y_test_values, dynamically_selected_outputs, average='macro')
    
    return faramarz_accuracy_mean, faramarz_f1_mean, faramarz_accuracy_entropy, faramarz_f1_entropy

def stackedAggregationComplete(X_train, X_test, y_train, y_test, decoded_splits, classifier, meta_classifier, random_state = 42):

    # Auxiliar data structures
    test_outputs_matrix = []

    # Dictionary to store the validation's predictions for each view
    validation_outputs_dict = {key: pd.Series(dtype=float) for key in decoded_splits.keys()}
    validation_outputs_dict["target"] = pd.Series(dtype = float)

    # Determine the k-fold Cross-Validation folds:
    skf_stacked = StratifiedKFold(n_splits=10, random_state = random_state, shuffle = True)

    for fold, (train_index_stack, validation_index) in enumerate(skf_stacked.split(X_train, y_train)):

        X_train_stack = X_train.iloc[train_index_stack]#.values
        X_validation_stack = X_train.iloc[validation_index]#.values
        y_train_stack_values = y_train.iloc[train_index_stack].values.ravel()
        y_validation_stack = y_train.iloc[validation_index].values.ravel()

        # For each view
        for key in decoded_splits.keys():

            columns = decoded_splits[key]
            X_train_stack_view = X_train_stack[columns].values
            X_validation_view = X_validation_stack[columns].values

            # Training step - individual learning for each view
            model = classifier.fit(X_train_stack_view, y_train_stack_values)
            validation_outputs = model.predict(X_validation_view)

            validation_outputs_dict[key] = pd.concat([validation_outputs_dict[key], pd.Series(validation_outputs)])

        validation_outputs_dict["target"] = pd.concat([validation_outputs_dict["target"], pd.Series(y_validation_stack)])

    for key in validation_outputs_dict.keys():
        validation_outputs_dict[key] = list(validation_outputs_dict[key])

    meta_learner_df = pd.DataFrame(validation_outputs_dict)
    
    # Meta-learning steps
    meta_learner_train = meta_learner_df.drop(columns = "target").values
    meta_learner_labels = meta_learner_df["target"].values.ravel()

    meta_model = meta_classifier.fit(meta_learner_train, meta_learner_labels)

    # Re-training the base classifiers, then obtaining their outputs in the test set

    y_train_values = y_train.values.ravel()
    y_test_values = y_test.values.ravel()  

    # For each view
    for key in decoded_splits.keys():

        columns = decoded_splits[key]
        X_train_view = X_train[columns].values
        X_test_view = X_test[columns].values

        # Training step - individual learning for each view
        model = classifier.fit(X_train_view, y_train_values)
        test_outputs = model.predict(X_test_view)
        test_outputs_matrix.append(test_outputs)

    test_outputs_matrix = np.array(test_outputs_matrix).T

    assert test_outputs_matrix.shape[0] == X_test.shape[0]

    # Using the meta-classifier to predict the validation's outputs

    meta_learning_outputs = meta_model.predict(test_outputs_matrix)

    meta_learning_accuracy = accuracy_score(y_test_values, meta_learning_outputs)
    meta_learning_f1 = f1_score(y_test_values, meta_learning_outputs, average='macro')

    return meta_learning_accuracy, meta_learning_f1

'''
def stackedAggregationComplete(X_train, X_test, y_train, y_test, decoded_splits, classifier, meta_classifier):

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
    meta_learning_f1 = f1_score(y_test_values, meta_learning_outputs, average='macro')

    return meta_learning_accuracy, meta_learning_f1
'''

# Determinação de voto majoritário dentre uma lista de saídas preditivas
def majorityVoteAggregationComplete(X_train, X_test, y_train, y_test, decoded_splits, classifier):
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
    maj_vote_f1 = f1_score(y_test_values, maj_vote_results, average='macro')

    return maj_vote_accuracy, maj_vote_f1