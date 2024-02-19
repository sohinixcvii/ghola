import numpy as np
import emcee
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from scipy.linalg import inv
import functions as fn
import scipy.optimize as opt

dpk = np.loadtxt('data/data_amp_total_silva')  
nbins = np.loadtxt('data/nbins')  
  
params_test=np.loadtxt('data/params_silva')
params_test[:,0]=[p*0.0073 for p in params_test[:,0]]

i=[6589,5716,1050,5782,3844,6853,3089,7190]
# i=[6589]
# data=dpk[i]
# truth=params_test[i]
# print("Data: ",data)
# print("True params: ",truth)
prior_bounds = {
    "mhmin": (0.073, 5.99),  # Min and max values for mhmin
    "nion": (10, 200),     # Min and max values for nion
    "rmfp": (1.12, 40.32)    # Min and max values for rmfp
}

# Define a function to check if parameters are within the prior bounds
def in_bounds(params, bounds):
    return all([bounds[param][0] <= val <= bounds[param][1] for param, val in zip(bounds.keys(), params)])

def log_prior(params):
    if in_bounds(params, prior_bounds):
        return 0.0
    return -np.inf

def log_likelihood(params, data, nbins, noise=0):
    params = fn.par_mcmc(params).reshape(1, -1)
    pred = model.predict(params, verbose=0).reshape([1, 10])
    pred = fn.inv_tr2(pred)
    model_th = pred.reshape([1, 5])
    if len(data)>1:
        eye=np.eye(len(data))
    else:
        eye = np.eye(len(data[0,:]))
    if np.sum(nbins) != 0.:
        cov = abs(data ** 2) / nbins
        cov = cov + np.abs(noise)
        cov = eye * cov
        cov_inv = np.linalg.inv(cov)

    else:
        cov = np.abs(noise)
        cov = eye * cov
        cov_inv = np.linalg.inv(cov)
    diff = np.subtract(model_th, data).reshape([1, -1])
    rmse = np.sqrt(np.mean(np.square(np.dot(cov_inv,diff.T))))
    logl = -rmse / 2.0
    return logl

def log_probability(params, data, nbins):
    lp = log_prior(params)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(params, data, nbins)

# Initializing the sampler
ndim = 3  # Number of parameters
nwalkers = 50  # Number of MCMC walkers
nburn = 300 # Number of burn-in steps
nsteps = 4000  # Number of steps to run

# Initial positions of the walkers
starting=[[2.95,109.95,20.71]]  # these are means of each param
starting_guesses=np.empty([nwalkers,ndim])

def callback(xk, convergence):
    print(f"Iteration: {callback.iteration}, Parameters: {xk}, Convergence: {convergence}")
    callback.iteration += 1

# Initialize iteration counter
# callback.iteration = 0
# print("Optimizing prior...")
# nll = lambda *args: -log_likelihood(*args)
# bnds = ((0.073, 5.99), (10, 200), (1.12,40.32))
# result = opt.differential_evolution(nll, bounds=bnds, args=(data, nbins),callback=callback,maxiter=200)
# print ("Result of optimization: ",result)
'''Starting from optimized value'''
# print("Starting from optimized values")
#factors of randn here are std/2 for each param
# starting_guesses[:,0]=[result['x'][0]+0.86*np.random.randn(1) for i in range(nwalkers)] 
# starting_guesses[:,1]=[result['x'][1]+27.3*np.random.randn(1) for i in range(nwalkers)]
# starting_guesses[:,2]=[result['x'][2]+np.abs(5.98*np.random.randn(1)) for i in range(nwalkers)]

'''Starting from mean locations'''
print("Starting from mean")
starting_guesses[:,0]=[starting[0][0]+0.073*np.random.randn(1) for i in range(nwalkers)]
starting_guesses[:,1]=[starting[0][1]+2.73*np.random.randn(1) for i in range(nwalkers)]
starting_guesses[:,2]=[starting[0][2]+0.598*np.random.randn(1) for i in range(nwalkers)]

print("starting guesses: ",starting_guesses)

# model_names=('cross_model.h5','cross_model_silva.h5','cross_model_silva_v1.h5','cross_model_silva_v2.h5','cross_model_total_silva.h5')
mod_names=['cross_model_silva_v3.h5','cross_model_silva_v4.h5']
# Create the sampler
print("Sampler config:\nWalkers: ",nwalkers,"\nBurnin steps: ",nburn,"\nSteps: ",nsteps,"\nModel: cross_model.h5")
for mod in mod_names:
    model = load_model(mod)
    print("Model version: ",mod)
    for c in i:
        data=dpk[c]
        truth=params_test[c]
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
        np.save("emcee_"+mod.split('.')[0]+'_'+str(c)+".npy", samples)