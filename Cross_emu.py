#!/usr/bin/env python
# coding: utf-8


import numpy as np
import sklearn.model_selection as sm
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras as ks
from keras.callbacks import EarlyStopping
from keras.callbacks import ModelCheckpoint
import matplotlib as mpl
import matplotlib.pyplot as plt
import tensorflow as tf
from functions import *
from ann_input import *
import pandas as pd
from datetime import datetime
import time 

st=time.time()
print(datetime.now())

## getting specifics and storing as appropriate data types
epochs=1000
#input("Enter number of epochs: ")    #number of epochs
batch=64
#input("Enter batch size: ")           #batch size
thres_acc=0.99     #threshold accuracy for early stopping


#loading dataset
params=np.loadtxt(params_p)
params[:,0]=[p*0.0073 for p in params[:,0]]
params=np.log10(params)

dpk=np.loadtxt(dpk_p)
params_train,params_test,pk_train,pk_test = sm.train_test_split(params,dpk, test_size=0.1,shuffle=False)

print("Hyperparameters: ",HP)
print("Test print: \n dpk test: ",pk_test[0],"\n dpk train: ",pk_train[0])
print("Test print: \n params train: ",params_train[0],"\n params test: ",params_test[0])

#building and training the model
pred=build_model(params_train,pk_train,params_test,pk_test,epochs,batch,val_frac,HP['num_layers'],HP['units'],HP['dropout'],
                       HP['dropout rate'],HP['lr'],HP['activation'],HP['loss'])

print("Test dpk: ",pk_test[0])
print("Prediction: ",pred[0])
pred_tr=inv_tr(pred)
pk_test_tr=inv_tr(pk_test)
print("Test pk [0] after inverse transform: ", pk_test_tr[0])
print("Prediction (after inverse transform): ")
print(pred_tr[0])

with open("predictions","w+") as f:
    np.savetxt(f,pred_tr)

#getting r2 score and nrmse for this model
r2(pk_test_tr,pred_tr)
nrmse(pk_test_tr,pred_tr)

tt=time.time()-st
print("Time taken: ",time.strftime("%H-%M-%S",time.gmtime(tt)))
