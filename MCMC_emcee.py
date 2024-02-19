import numpy as np
import emcee
import os

from tensorflow.keras.models import load_model
from scipy.linalg import inv
import scipy.optimize as opt

import functions as fn
from functions_mcmc import *
from mcmc_input import *

print('...emcee run...')
print("Run config: \nModel: %s, \nNumber of walkers: %d, \nBurn in iterations: %d, \nNumber of iterations: %d, \nParameter Space: "%(mod_names,nwalkers,nburn,nsteps),prior_bounds)

try:
    os.mkdir('emcee_results')
    print("Results directory created")
except OSError as error:
    print("Directory exists. Moving on...")

# Create the sampler
for c in i:
    data=dpk[c]
    truth=params_test[c]
    starting_guesses=init_guesses(data,nbins,start_type)
    print("starting guesses: ",starting_guesses)
    print("Index: ",c)
    print("Data: ",data)
    print("Parameters: ",truth)
    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability, args=(data, nbins),moves=emcee.moves.StretchMove())
                                    # [(emcee.moves.DEMove(),0.8),(emcee.moves.DESnookerMove(),0.2)])

    # Run burn-in
    state = sampler.run_mcmc(starting_guesses, nburn, progress=True)
    print("Burn-in acceptance fraction: ",np.mean(sampler.acceptance_fraction))
    sampler.reset()

    # Run MCMC
    sampler.run_mcmc(state, nsteps, progress=True)
    print("Run acceptance fraction: ",np.mean(sampler.acceptance_fraction))
    # Extracting the samples (after burn-in)
    samples = sampler.get_chain(flat=True)

    print("Done! Chains saved in file: emcee_results/emcee_"+mod.split('.')[0]+'_'+str(c)+".npy")
    np.save("emcee_results/emcee_"+mod.split('.')[0]+'_'+str(c)+".npy", samples)