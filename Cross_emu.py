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
import functions as fn
from functions import *
from ann_input import *
import pandas as pd
from datetime import datetime
import time 

st=time.time()
print(datetime.now())

## getting specifics and storing as appropriate data types
epochs=1000
batch=64
thres_acc=0.99     #threshold accuracy for early stopping



#loading dataset
params=np.loadtxt(params_p)
params[:,0]=[p*0.0073 for p in params[:,0]]
params=np.log10(params)

dpk=np.loadtxt(dpk_p)
params_train,params_test,pk_train0,pk_test0 = sm.train_test_split(params,dpk, test_size=0.1,shuffle=False)

sign_train,pk_train=tr(pk_train0)
sign_test,pk_test=tr(pk_test0)

'''training sign model'''
print("Training sign model \n \n")

print("Test print: \n sign test: ",sign_test[0],"\n sign train: ",sign_train[0])
print("Test print: \n params train: ",params_train[0],"\n params test: ",params_test[0])

flag='sign'
#building and training the model
pred=fn.build_model(params_train,sign_train,params_test,sign_test,epochs,batch,val_frac,thres_acc,HP['num_layers_'+flag],HP['units_'+flag],HP['dropout_'+flag],
                       HP['dropout rate_'+flag],HP['lr_'+flag],HP['activation_'+flag],HP['loss_'+flag],flag)

print("Test sign: ",sign_test[0])
print("Prediction: ",pred[0])

pred_sign=np.empty((len(sign_test),len(sign_test[0])))
for i in range(len(sign_test)):
    for j in range(len(sign_test[0])):
        if pred[i,j]>0.5:
            pred_sign[i,j]=1
        else:
            pred_sign[i,j]=0


'''training amplitude model'''
print("\n \n Training amplitude model \n \n")
print("Test print: \n dpk test: ",pk_test[0],"\n dpk train: ",pk_train[0])

flag='amp'

#building and training the model
pred=fn.build_model(params_train,pk_train,params_test,pk_test,epochs,batch,val_frac,thres_acc,HP['num_layers_'+flag],HP['units_'+flag],HP['dropout_'+flag],
                       HP['dropout rate_'+flag],HP['lr_'+flag],HP['activation_'+flag],HP['loss_'+flag],flag)

print("Dpk before transform: ",pk_test[0])
print("Amplitude prediction before transform: ",np.abs(pred[0]))

#inverse transforms
pred_tr=inv_tr(pred_sign,pred)

print("Test pk [0] after inverse transform: ", pk_test[0])
print("Prediction (after inverse transform): ")
print(pred_tr[0])

with open("predictions","w+") as f:
    np.savetxt(f,pred_tr)

err_s=0
#getting percentage of correct sign predictions
for i in range(len(pred_tr)):
    for j in range(len(pred_tr[0])):
        if pred_sign[i,j]==sign_test[i,j]:
            err_s=err_s+1
err_s=err_s/(len(pred_tr)*len(pred_tr[0]))
print("Percentage of signs predicted correctly: ",err_s*100)

#getting r2 score and nrmse for this model
fn.r2(pk_test,pred_tr)
fn.nrmse(pk_test,pred_tr)

tt=time.time()-st
print("Time taken: ",time.strftime("%H-%M-%S",time.gmtime(tt)))
