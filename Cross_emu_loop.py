#!/usr/bin/env python
# coding: utf-8

# In[21]:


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


# In[22]:

## getting specifics and storing as appropriate data types
epochs=1000    #number of epochs
batch=4           #batch size
thres_acc=0.99     #threshold accuracy for early stopping
flag=input("Enter kmode index: ")
kmode=int(flag)
flag='k'+str(kmode)
epochs=int(epochs)
batch=int(batch)
thres_acc=float(thres_acc)

#loading dataset
path = 'data/'
data=np.loadtxt(path+'cross_dpk_sorted',usecols=kmode) #powerspectrum with sign
params = np.loadtxt(path+'LH_sorted',skiprows=1)                        #params
k = np.loadtxt(path+'cross_k')
k=k[kmode]                                     # k-values
nbins = np.loadtxt(path+'cross_nbins')
nbins=nbins[kmode]

pk=np.empty((600,2))
for i in range(len(data)):
    if (data[i]<0):
        pk[i,0]=0
    else:
        pk[i,0]=1
    pk[i,1]=np.log(np.abs(data[i]))/10

#splitting data set into training set and test set
params_train,params_test,pk_train,pk_test = sm.train_test_split(params,pk, test_size=0.1, random_state=10,shuffle=True)
fn.save_to_file(pk_test,'pk_test')
fn.save_to_file(params_test,'params_test')

#scaling data to have a value between 0 and 1 using MinMaxScaler
scaler_1=MinMaxScaler(feature_range=(0, 1))
scaler_1.fit(params_train)
params_train=scaler_1.transform(params_train)

scaler_4=MinMaxScaler(feature_range=(0, 1))
scaler_4.fit(params_test)
params_test=scaler_4.transform(params_test)

# In[40]:


#building and training the model
# %time
pred=fn.build_model(params_train,pk_train,params_test,pk_test,epochs,batch,0.1,thres_acc,flag)


# In[41]:

pk_test[:,1]=10*np.exp(pk_test[:,1])
pred[:,1]=10*np.exp(pred[:,1])


# In[42]:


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


# In[43]:


err=(pred_sign-test_sign)/test_sign
# print(np.mean(err)*100)
print("Mean percentage error: ", 100*np.mean(err))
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

err_m=(pred[:,1]-pk_test[:,1])/pk_test[:,1]
print("Average percentage error in magnitude  prediction is: ",100*np.mean(err_m))

# In[ ]:


#inverse transforming data to true values
#saving data to file
fn.save_to_file(pred_sign,'predictions')
