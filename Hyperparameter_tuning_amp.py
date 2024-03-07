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
    model.add(keras.layers.Dense(4,activation='linear')) #input layer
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
    model.add(keras.layers.Dense(10,activation='linear'))
    #Defining optimizer learning rate as a hyperparameters
    learning_rate=hp.Float("lr",min_value=lr_range[0],max_value=lr_range[1],sampling='log')
    es=EarlyStopping(monitor='accuracy',baseline=None,patience=50,verbose=0,min_delta=0.0001,mode='max',)
    mc=ModelCheckpoint('sign_bestmodel',monitor='accuracy',save_best_only=True,verbose=0)
    model.compile(
                optimizer=keras.optimizers.legacy.Adam(learning_rate=learning_rate),
                loss=hp.Choice("loss",['mse','categorical_crossentropy','binary_crossentropy']),
                metrics=["accuracy","mse"]
                )
    return model


# In[3]:
hyper=keras_tuner.HyperParameters()
def model_tuner(target,dir_name,tuner_choice):
    if tuner_choice=='HyperBand':
        tuner=keras_tuner.Hyperband(
            hypermodel=build_model,
            objective=target,
            max_epochs=100,
            factor=3,
            hyperband_iterations=2,
            # seed=None,
            # hyperparameters=None,
            tune_new_entries=True,
            allow_new_entries=True,
            max_consecutive_failed_trials=20
            # **kwargs
            )
    elif tuner_choice=='BayesOpt':
        tuner = keras_tuner.BayesianOptimization(

                    hypermodel=build_model,
                    objective=target,
                    max_trials=100,
                    executions_per_trial=3,
                    directory=dir_name,
                    project_name=mod_name,
                    max_consecutive_failed_trials=20
                    )
    return tuner

#loading and transforming data
data=np.loadtxt(dpk_p)
data=tr(data)
k=np.loadtxt(k_p)

#loading and transforming parameters
params=np.loadtxt(params_p)         #params
params[:,0]=[p*0.0073 for p in params[:,0]]
params=par_tr_std_sc(params)

print("Shape of params:",params.shape, "Shape of data: ",np.shape(data))


print("\n \n \n \n Tuning prediction model")
#Splitting whole dataset into training set and test set. 90% split
params_traino,params_test,pk_traino,pk_test = sm.train_test_split(params,data, test_size=test_frac,shuffle=True)

#Splitting training set for validation and training (required for hyperparameter optimization)
params_train,params_val,pk_train,pk_val = sm.train_test_split(params_traino,pk_traino, test_size=val_frac,shuffle=True)

tuner=model_tuner(target,'amp_results',tuner_choice)
#Performing the optimization and printing results. Takes at least 30 mins. 
#tuner.search(params_train, pk_train, epochs=train_epochs, validation_data=(params_val, pk_val),verbose=0)
tuner.results_summary()

tt=time.time()-st
print("Time taken: ",time.strftime("%H-%M-%S",time.gmtime(tt)))
