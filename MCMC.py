import numpy as np
import time
import os

from cosmoHammer import MpiCosmoHammerSampler
from cosmoHammer import LikelihoodComputationChain
from cosmoHammer import CosmoHammerSampler
from cosmoHammer.util import Params

from tensorflow import keras as ks

from functions import *
from ann_input import *
from functions_mcmc import *
from mcmc_input import *

st=time.time()
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

fn_t=dpk[i]
print("...CosmoHammer run...")
try:
    os.mkdir("CosmoHammer_results")
    print("Results directory created.")
except OSError as error:
    print("Directory exists. Moving on...")

print("Run Config: \nNumber of steps: ",nsteps,"\n Number of walkers: ",nwalkers_cosmo)
print("Priors: ",prior)
for el in range(len(i)):
    print("Index: ",i[el])
    print("True Parameters: ",params_test[i[el]])
    print("Data: ",fn_t[el])
    st_l=time.time()
    sampler=RunMCMC(prior=prior,data=fn_t[el],nbins=nbins,model='pk')
    sampler.load_model()
    sampler.sampler(walker_ratio=nwalkers_cosmo,burnin=0,samples=nsteps,num=i[el])
    tt_l=time.time()-st_l
    os.rename('pk'+str(i[el])+'.out','CosmoHammer_results/pk'+str(i[el])+'.out')
    os.rename('pk'+str(i[el])+'prob.out','CosmoHammer_results/pk'+str(i[el])+'prob.out')
    # os.rename('pk'+str(i[el])+'burninstate.out','CosmoHammer_results/pk'+str(i[el])+'burninstate.out')
    os.rename('pk'+str(i[el])+'burninprob.out','CosmoHammer_results/pk'+str(i[el])+'burninprob.out')
    os.rename('pk'+str(i[el])+'burnin.out','CosmoHammer_results/pk'+str(i[el])+'burnin.out')
    os.rename('pk'+str(i[el])+'.log','CosmoHammer_results/pk'+str(i[el])+'.log')
    print("Done! Chains saved in: CosmoHammer_results/pk"+str(i[el])+".out")
    print("Time taken for loop ",i[el],":",time.strftime("%H-%M-%S",time.gmtime(tt_l)))