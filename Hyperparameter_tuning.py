#!/usr/bin/env python
# coding: utf-8

# In[24]:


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
# In[25]:
kmodes=[0,1,2,3]

def build_model(hp):
    model=keras.Sequential()
    model.add(keras.layers.Dense(2,activation='relu'))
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
    model.add(keras.layers.Dense(2,activation='relu'))
    #Defining optimizer learning rate as a hyperparameters
    learning_rate=hp.Float("lr",min_value=lr_range[0],max_value=lr_range[1],sampling='log')
    model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                loss="mse",
                metrics=["accuracy"]
                )
    return model
# In[26]:

#kmodes=[0]
build_model(keras_tuner.HyperParameters())
for kmode in kmodes:
    mod_name="k"+str(kmode)
    print("Model name: ",mod_name," \n")
    # kmode=input("Enter k mode axis: ")
    hyper=keras_tuner.HyperParameters()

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
                     max_trials=100,
                     executions_per_trial=3,
                     directory='tuning_results_bayesopt',
                     project_name=mod_name
                     )

    path = 'data/'
    pk_train0=np.loadtxt(path+'pk_train',usecols=kmode) #powerspectrum with sign
    params_traino = np.loadtxt(path+'params_train')                        #params
    k = np.loadtxt(path+'cross_k')
    k=k[kmode]                                     # k-values
    nbins = np.loadtxt(path+'cross_nbins')
    nbins=nbins[kmode]
    # print("PK shape: ",np.shape(pk_train0))
    pk_traino=np.empty((len(pk_train0),2))
    for i in range(len(pk_train0)):
        if (pk_train0[i]<0):
            pk_traino[i,0]=0
        else:
            pk_traino[i,0]=1.0
        # print(np.log10(np.abs(pk_train0[i])))
        pk_traino[i,1]=np.log10(np.abs(pk_train0[i]))
    params_traino=np.log10(params_traino)
    params_train,params_val,pk_train,pk_val = sm.train_test_split(params_traino,pk_traino, test_size=0.2,shuffle=False)

    tuner.search(params_train, pk_train, epochs=50, validation_data=(params_val, pk_val),verbose=0)
    tuner.results_summary()
    print(" \n")
