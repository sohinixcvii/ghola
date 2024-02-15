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
# params=np.log10(params)
for p in range(3):
    params[:,p]=par_tr_std_sc(params[:,p])

dpk=np.loadtxt(dpk_p)
print("Before transform: ", dpk[0])
dpk=tr(dpk)
print("After transform: ",dpk[0])
params_train,params_test,pk_train,pk_test = sm.train_test_split(params,dpk, test_size=0.1,shuffle=False)


print("Test print: \n dpk test: ",pk_test[0],"\n dpk train: ",pk_train[0])
print("Test print: \n params train: ",params_train[0],"\n params test: ",params_test[0])

#building and training the model
pred=build_model(params_train,pk_train,params_test,pk_test,epochs,batch,val_frac,thres_acc,HP['num_layers'],HP['units'],HP['dropout'],
                       HP['dropout rate'],HP['lr'],HP['activation'],HP['loss'],'amp')

print("Test dpk: ",pk_test[0])
print("Prediction: ",pred[0])
pred_tr=inv_tr(pred)
pk_test_tr=inv_tr(pk_test)
print("Test pk [0] after inverse transform: ", pk_test_tr[0])
print("Prediction (after inverse transform): ")
print(pred_tr[0])

with open('data/pk_test_silva','w+') as f:
    np.savetxt(f,pk_test_tr)

with open("data/predictions_silva","w+") as f:
    np.savetxt(f,pred_tr)

err_s=0
c=int(len(pred[0])/2)
#getting percentage of correct sign predictions
for i in range(len(pred_tr)):
    for j in range(c):
        if pred_tr[i,j]==pk_test[i,j]:
            err_s=err_s+1
err_s=err_s/(len(pred_tr)*(len(pred_tr[0])/2))
print("Percentage of signs predicted correctly: ",err_s*100)

#getting r2 score and nrmse for this model
r2(pk_test_tr[:,5:],pred_tr[:,5:])
nrmse(pk_test_tr[:,5:],pred_tr[:,5:])

tt=time.time()-st
print("Time taken: ",time.strftime("%H-%M-%S",time.gmtime(tt)))
