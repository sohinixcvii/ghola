from numpy import *
import numpy as np
import sys,os
import math
import pickle

import numpy as np
import emcee
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from scipy.linalg import inv
import functions as fn


model = load_model('cross_model.h5')  # Load your TensorFlow model
dpk = np.loadtxt('data/data_amp_total_silva')  # example data loading
nbins = np.loadtxt('data/nbins')  # example nbins loading
params=np.loadtxt('data/params_silva')
params[:,0]=[p*0.0073 for p in params[:,0]]

i=[4792]

truth = params[i]
data = dpk[i]

logzeta_true = 2
logM_true= 10
prior0=[4.56,117,6.0]

#RAGHU#z_obs ==Measured power spectrum
#RAGHU#[x_true, y_true] == k_i where the power spectrum is measured.
#RAGHU#[alpha,betax,betay,eps]==[Mmin, zeta, TS] in our case.
#RAGHU#[alpha_true, beta_x_true, beta_y_true, eps_true] these are guess values or initial values to start the mcmc
##

def in_bounds(params, bounds):
    return all([bounds[param][0] <= val <= bounds[param][1] for param, val in zip(bounds.keys(), params)])

#RAGHU#In our case the range of the Mmin, zeta, Ts parameters are prior. If any point is chosen outside, return will be -inf. 
def lnprior(p):
    # The parameters are stored as a vector of values, so unpack them
    mhmin, nion, rmfp = p
    if in_bounds(params, prior_bounds):
        return 0.0  # Log(1) for uniform priors within the bounds
    return -np.inf  # Log(0) outside the bounds, indicating impossible parameter values

#RAGHU# we can define loglikelihood by -chi_square.
def lnlike(p,x,z):
    mhmin,nion,rmfp=p
    params = np.log10([mhmin,nion,rmfp]).reshape(1, -1)
    pred = model.predict(params, verbose=0).reshape([1, 10])
    pred = fn.inv_tr2(pred)  # Assuming inv_tr2 is your transformation function
    model_th = pred.reshape([1, 5])

    logzeta, logM = p
    logmodel = loaded_model.predict(np.vstack((logzeta,logM)).reshape(1,-1))
    model = (10.**logmodel)*(phi)**2.
    model = model[0][x]
#RAGHU# in our case model PS will be estimated using the emulator.
    # the likelihood is sum of the lot of normal distributions
    eps = eps_true
    denom = power(eps,2)
    lp = -0.5*sum(power((z - model),2)/denom + log(denom) + log(2*pi))
    return lp

def lnprob(p,x,z):
    lp = lnprior(p)
    if not isfinite(lp):
        return -inf
    return lp + lnlike(p,x,z)

## pymc documentation recommends finding the maximum likelihood using scipy's optimize module:
import scipy.optimize as opt
nll = lambda *args: -lnlike(*args)
result = opt.minimize(nll, [logzeta_true, logM_true],
                      args=(x_true,z_obs))
print (result['x'])


##We chose number of initial points as Nwalker. Ndim is the number of our model parameter. 
Nwalker,Ndim = 50,2
p0 = [result['x']+1.e-2*random.randn(Ndim) for i in range(Nwalker)]

##If we change 1e-1 to 9e-1 (lets say), 50 chosen points will be far away from each other.s

import emcee
sampler = emcee.EnsembleSampler(Nwalker,Ndim,lnprob, args=(x_true,z_obs))
sampler.run_mcmc(p0, 2000) 
#We run 1000 interation with 50 initial points. Thus total number of points will be 50000.
samples = sampler.chain[:, 0:, :].reshape((-1, Ndim))

##Below if to plot triangular plot. If you can replace this script, that will be better.
import os
import matplotlib.pyplot as plt
import corner_RG

samp   = np.array(samples)
labels = ['logzeta','logM']
corner_RG.corner_density(samp, flavor='hist', labels=labels)
import matplotlib.pyplot as plt
plt.savefig('./mcmc.png')





