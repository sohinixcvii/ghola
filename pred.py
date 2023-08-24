import numpy as np

from tensorflow import keras as ks

#import MCMC_CosmoHammer as mcmc
import time
import os

import matplotlib.pyplot as plt
import matplotlib as mpl

from tqdm import tqdm

params=np.loadtxt('data_new/parameters',delimiter=',')
sign_m = ks.models.load_model('sign_model.h5')
amp_m = ks.models.load_model('amp_model.h5')
params[:,0]=[p*0.0073 for p in params[:,0]]
params=np.log10(params)
print("Some params",params[:2])
model_th=[]
for el in tqdm(params):
    par = np.reshape(el, (1, 3))

    sign=sign_m.predict(par)
    amp=amp_m.predict(par)
    for t in range(len(sign)):
        if sign[:,t]>0.5:
            amp[:,t]=np.abs(amp[:,t])
        else:
            amp[:,t]=-1*np.abs(amp[:,t])
    model_th.append(np.array(amp))

model_th_tr=1000*model_th
print("Some predictions: ", model_th_tr[:2])
with open('predictions_total','w+') as fn:
    np.savetxt(fn,model_th_tr)
