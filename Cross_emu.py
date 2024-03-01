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
from tqdm import tqdm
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
params_train,params_test,pk_train,pk_test = sm.train_test_split(params,dpk, test_size=test_frac,shuffle=True)


print("Test print: \n dpk test: ",pk_test[0],"\n dpk train: ",pk_train[0])
print("Test print: \n params train: ",params_train[0],"\n params test: ",params_test[0])

# building and training the model
pred=build_model(params_train,pk_train,params_test,pk_test,epochs,batch,val_frac,thres_acc,HP['num_layers'],HP['units'],HP['dropout'],
                       HP['dropout rate'],HP['lr'],HP['activation'],HP['loss'])

print("Test dpk: ",pk_test[0])
print("Prediction: ",pred[0])
pred_tr=inv_tr2(pred)
pk_test_tr=inv_tr2(pk_test)
pk_train_tr=inv_tr2(pk_train)
print("Test pk [0] after inverse transform: ", pk_test_tr[0])
print("Prediction (after inverse transform): ")
print(pred_tr[0])

with open('data/pk_test_silva','w+') as f:
    np.savetxt(f,pk_test_tr)

with open('data/pk_train_silva','w+') as f:
    np.savetxt(f,pk_train_tr)

with open('data/params_test_silva','w+') as f:
    np.savetxt(f,params_test)

with open('data/params_train_silva','w+') as f:
    np.savetxt(f,params_train)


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
print("Test space metrics: ")
r2(inv_tr2(pk_test),inv_tr2(pred))
nrmse(inv_tr2(pk_test),inv_tr2(pred))

m=ks.models.load_model('cross_model_silva.h5')

print("Predicting on training params: ")
pred=[]
for par in tqdm(params_train):
    par=par.reshape(1,-1)
    model_th=m.predict(par,verbose=0).reshape([1, 10])
    pred.append(inv_tr2(model_th))
pred=np.array(pred)
print(np.shape(pred))
print("Train space metrics: ")
r2(inv_tr2(pk_train),pred[:,0,:])
nrmse(inv_tr2(pk_train),pred[:,0,:])

tot_pred=np.append(pred[:,0,:],pred_tr)
tot_pk=np.append(pk_train_tr,pk_test_tr)
print("Total space metrics: ")
r2(tot_pk,tot_pred)
nrmse(tot_pk,tot_pred)

# print("Time taken: ",time.strftime("%H-%M-%S",time.gmtime(tt)))
