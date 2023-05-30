import numpy as np
import math
import sklearn.model_selection as sm
from sklearn.preprocessing import MinMaxScaler

def dpk_conv():
    path = 'data/'
    pk = np.loadtxt(path+'cross_pk')            #powerspectrum
    params = np.loadtxt(path+'LH_updated',skiprows=1)                        #params
    k = np.loadtxt(path+'cross_k')                                     # k-values
    nbins = np.loadtxt(path+'cross_nbins')

    p=math.pi
    c=3e8
    f_dpk=open('data/cross_dpk_pm','w+')
    f_er=open('data/cross_er','w+')
    for i in range(len(pk)):
        pk_temp=pk[i]
        for el in range(0,len(k)):
            am=k[el]**3*pk_temp[el]/(2*p**2)
            if am==0:
                f_dpk.write('0.001')
                f_er.write(str(0.001/np.sqrt(nbins[el])))
#            elif am<0:
#                f_dpk.write(str(-1*am))
#                f_er.write(str(am/np.sqrt(nbins[el])))
            else:
                f_dpk.write(str(am))
                f_er.write(str(am/np.sqrt(nbins[el])))
            f_dpk.write('\t')
            f_er.write('\t')
        f_dpk.write('\n')
        f_er.write('\n')
    f_dpk.truncate()
    f_er.truncate()
    f_dpk.close()
    f_er.close()

def splitting_scaling():
    path = 'data/'
    pk = np.loadtxt(path+'cross_dpk')            #powerspectrum
    params = np.loadtxt(path+'LH_updated',skiprows=1)                        #params
    k = np.loadtxt(path+'cross_k')                                     # k-values
    nbins = np.loadtxt(path+'cross_nbins')


    params_train,params_test,pk_train,pk_test = sm.train_test_split(params,pk, test_size=0.1, random_state=10,shuffle=True)

    scaler_1=MinMaxScaler()
    scaler_1.fit(params_train)
    params_test=scaler_1.transform(params_test)
    params_train=scaler_1.transform(params_train)
    scaler_2=MinMaxScaler()
    scaler_2.fit(pk_train)
    pk_train=scaler_2.transform(pk_train)
    pk_test=scaler_2.transform(pk_test)

    return params_train,params_test,pk_train,pk_test

dpk_conv()
