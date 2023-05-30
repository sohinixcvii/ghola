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
from ann_input import *


## getting specifics and storing as appropriate data types
epochs=input("Enter number of epochs: ")    #number of epochs
batch=input("Enter batch size: ")           #batch size
thres_acc=input("Threshold accuracy: ")     #threshold accuracy for early stopping
flag=input("Enter kmode index: ")
kmode=int(flag)
flag=str(kmode)
epochs=int(epochs)
batch=int(batch)
thres_acc=float(thres_acc)

#loading dataset
path = 'data/'
pk_train0=np.loadtxt(path+'pk_train',usecols=kmode) #powerspectrum with sign
pk_test0=np.loadtxt(path+'pk_test',usecols=kmode) #powerspectrum with sign
params_train = np.loadtxt(path+'params_train')  #params train
params_test=np.loadtxt(path+"params_test")
k = np.loadtxt(path+'cross_k')
k=k[kmode]                                     # k-values
nbins = np.loadtxt(path+'cross_nbins')
nbins=nbins[kmode]

pk_train=np.empty((len(pk_train0),2))
for i in range(len(pk_train0)):
    if (pk_train0[i]<0):
        pk_train[i,0]=0
    else:
        pk_train[i,0]=1
    pk_train[i,1]=np.log10(np.abs(pk_train0[i]))
params_train=np.log10(params_train)

pk_test=np.empty((len(pk_test0),2))
for i in range(len(pk_test0)):
    if (pk_test0[i]<0):
        pk_test[i,0]=0
    else:
        pk_test[i,0]=1
    pk_test[i,1]=np.log10(np.abs(pk_test0[i]))
params_test=np.log10(params_test)

print(pk_test[0])
print(pk_train[0])
#building and training the model
# %time
pred=fn.build_model(params_train,pk_train,params_test,pk_test,epochs,batch,val_frac,thres_acc,HP['num_layers_'+flag],HP['units_'+flag],HP['dropout_'+flag],HP['dropout rate_'+flag],HP['lr_'+flag],HP['activation_'+flag],flag)


# In[41]:

pk_test[:,1]=np.power(pk_test[:,1],10)
pred[:,1]=np.power(pred[:,1],10)
print("raw prediction and test pk")
print(pred[0])
print(pk_test[0])



# In[42]:
#attaching signs to the pk values
pred_sign=np.empty(len(pk_test))
test_sign=np.empty(len(pk_test))
for i in range(len(pk_test)):
    if pred[i,0]<0.5:
        pred_sign[i]=-1*pred[i,1]
    else:
        pred_sign[i]=pred[i,1]
for i in range(len(pk_test)):
    if pk_test[i,0]<0.5:
        test_sign[i]=-1*pk_test[i,1]
    else:
        test_sign[i]=pk_test[i,1]

print("test sign and pred sign")
print(test_sign[0])
print(pred_sign[0])
#saving predictions to file
with open("data/predictions_k"+str(kmode),"w+") as f:
    np.savetxt(f,pred_sign,fmt="%.5f")

# In[43]:


err_s=0
for  i in range(len(pred)):
    if pred[i,0]<0.5:
        pred[i,0]=0
    else:
        pred[i,0]=1
    if pred[i,0]==pk_test[i,0]:
        err_s=err_s+1
err_s=err_s/len(pred)
print("Percentage of signs predicted correctly: ",err_s*100)

# err_m=(pred[:,1]-pk_test[:,1])/pk_test[:,1]
# print("Average percentage error in magnitude  prediction is: ",100*np.mean(err_m))

# In[ ]:
#getting r2 score and nrmse for this model
fn.r2(test_sign,pred_sign)
fn.nrmse(test_sign,pred_sign)