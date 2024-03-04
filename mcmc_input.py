import numpy as np
from cosmoHammer.util import Params
import time
import os
from functions import *
from ann_input import *
from functions_mcmc import *

dpk = np.loadtxt('data/data_amp_total_silva')
dpk=10*dpk
nbins = np.loadtxt('data/nbins')  

params_test=np.loadtxt('data/params_silva')
params_test[:,0]=[p*0.0073 for p in params_test[:,0]]

# i=[6589,5716,1050,5782,3844,6853,3089,7190]
# i=[1536, 2103]
i=[1381, 4074]
#i=[5745,6127]
prior_bounds = {
    "mhmin": (0.073, 5.99),  # Min and max values for mhmin
    "nion": (10, 200),     # Min and max values for nion
    "rmfp": (1.12, 40.32)    # Min and max values for rmfp
}

# Initializing the sampler
ndim = 3  # Number of parameters
nwalkers = 50  # Number of MCMC walkers
nwalkers_cosmo=8
nburn = 1000 # Number of burn-in steps
nsteps = 10000  # Number of steps to run
# model_names=('cross_model.h5','cross_model_silva.h5','cross_model_silva_v1.h5','cross_model_silva_v2.h5','cross_model_total_silva.h5')
mod_names='cross_model_silva.h5' #,'cross_model_silva_v4.h5']

# Initial positions of the walkers
starting=[[2.95,109.95,20.71]]  # these are means of each param

start_type='opt' #'opt' or 'mean' for emcee version


prior= Params(('Mhmin',[2.95,0.073,5.99,0.17510470007707432]),  #starts from mean and takes steps=0.1*std
              ('Nion', [109.95,10.0,200,8.46]),  #5.46580897393805
              ('Rmfp',[20.71,1.12,40.32,0.56]))
#peak, min., max., jump
