#!/usr/bin/env python
# coding: utf-8

# In[1]:
import warnings

#suppressing all the warnings
warnings.filterwarnings('ignore')

import keras_tuner
from tensorflow import keras
import sklearn.model_selection as sm
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from keras import losses
import math
pi=math.pi
from ann_input import *
import csv
from datetime import datetime
import time
from functions import *

st=time.time()
print(datetime.now())

def build_model(hp):
    model=keras.Sequential()
    model.add(keras.layers.Dense(3,activation='relu'))
    for i in range(hp.Int("num_layers",layer_range[0],layer_range[1])):
        model.add(
            keras.layers.Dense(
                #tune number of neurons
                units=hp.Int("units",min_value=neuron_range[0],max_value=neuron_range[1],step=4),
                #tune activation function to use
                activation=hp.Choice("activation",activ_range)
                    #,'softmin','sigmoid','softplus','softsign','selu']
                )
            )
    #Tune whether to use dropout
    dropout_rate=hp.Float("dropout rate",min_value=drop_rate_range[0],max_value=drop_rate_range[1])
    if hp.Boolean("dropout"):
        model.add(keras.layers.Dropout(rate=dropout_rate))
    model.add(keras.layers.Dense(160,activation='relu'))
    #Defining optimizer learning rate as a hyperparameters
    learning_rate=hp.Float("lr",min_value=lr_range[0],max_value=lr_range[1],sampling='log')
    model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                loss=hp.Choice("loss",['mse','categorical_crossentropy','binary_crossentropy']),
                metrics=["accuracy"]
                )
    return model


# In[3]:
hyper=keras_tuner.HyperParameters()
def model_tuner(target,dir_name,tuner_choice):
    if tuner_choice=='HyperBand':
        tuner=keras_tuner.Hyperband(
            hypermodel=build_model,
            objective=target,
            max_epochs=2,
            factor=2,
            hyperband_iterations=3,
            # seed=None,
            # hyperparameters=None,
            tune_new_entries=True,
            allow_new_entries=True,
            # **kwargs
            )
    elif tuner_choice=='BayesOpt':
        tuner = keras_tuner.BayesianOptimization(
                    hypermodel=build_model,
                    objective=target,
                    max_trials=10,
                    executions_per_trial=3,
                    directory=dir_name,
                    project_name=mod_name
                    )
    return tuner

data=np.loadtxt(dpk_p)
params=np.loadtxt(params_p)         #params
params[:,0]=[p*0.0073 for p in params[:,0]]
params=np.log10(params)
print("Shape of npk: ",np.shape(data))


'''------------------Tuning sign classification model-----------------------------------------'''
print("===================Tuning sign classification model=======================")
#Splitting whole dataset into training set and test set. 90% split
params_traino,params_test,pk_traino,pk_test = sm.train_test_split(params,data, test_size=test_frac,shuffle=True)

#Splitting training set for validation and training (required for hyperparameter optimization)
params_train,params_val,pk_train,pk_val = sm.train_test_split(params_traino,pk_traino, test_size=val_frac,shuffle=True)

tuner=model_tuner('accuracy','ham_results',tuner_choice)
#Performing the optimization and printing results. Takes at least 30 mins. 
tuner.search(params_train, pk_train, epochs=train_epochs, validation_data=(params_val, pk_val),verbose=0)
tuner.results_summary()

tt=time.time()-st
print("Time taken: ",time.strftime("%H-%M-%S",time.gmtime(tt)))
