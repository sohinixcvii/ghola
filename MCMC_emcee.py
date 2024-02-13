import numpy as np
import emcee
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from scipy.linalg import inv
import functions as fn
import scipy.optimize as opt

dpk = np.loadtxt('data/data_amp_total_silva')  
nbins = np.loadtxt('data/nbins')  
model = load_model('cross_model.h5')  
params_test=np.loadtxt('data/params_silva')
params_test[:,0]=[p*0.0073 for p in params_test[:,0]]

i=[4792]

data=dpk[i]
truth=params_test[i]
print("Data: ",data)
print("True params: ",truth)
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
    params = np.log10(params).reshape(1, -1)
    pred = model.predict(params, verbose=0).reshape([1, 10])
    pred = fn.inv_tr2(pred)
    model_th = pred.reshape([1, 5])
    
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
nwalkers = 8  # Number of MCMC walkers
nburn = 500 # Number of burn-in steps
nsteps = 10000  # Number of steps to run

# Initial positions of the walkers
starting=[[4.56,117,6]]
nll = lambda *args: -log_likelihood(*args)
bnds = ((0.073, 5.99), (10, 200), (1.12,40.32))

def callback(xk, convergence):
    print(f"Iteration: {callback.iteration}, Parameters: {xk}, Convergence: {convergence}")
    callback.iteration += 1

# Initialize iteration counter
callback.iteration = 0

result = opt.differential_evolution(nll, bounds=bnds, args=(data, nbins),callback=callback,maxiter=50)
print ("Result of optimization: ",result)

starting_guesses=[result['x']+1.e-2*np.random.randn(ndim) for i in range(nwalkers)]
print("starting guesses: ",starting_guesses)
# Create the sampler
sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability, args=(data, nbins))

# Run burn-in
state = sampler.run_mcmc(starting_guesses, nburn, progress=True)
sampler.reset()

# Run MCMC
sampler.run_mcmc(state, nsteps, progress=True)

# Extracting the samples (after burn-in)
samples = sampler.get_chain(flat=True)
np.save("emcee_test.npy", samples)
# Plotting or analysis comes here
# For example, to plot the trace of the first parameter:
# plt.plot(samples[:, 0])
# plt.xlabel('Step')
# plt.ylabel('Parameter value')
# plt.show()

# You can also use corner.py or ChainConsumer for more detailed analysis

# plt.savefig('im_'+str(m)+'_V4.png',bbox_inches='tight',dpi=100)