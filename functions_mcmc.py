import numpy as np
import time
import os

from tensorflow.keras.models import load_model
from scipy.linalg import inv
import scipy.optimize as opt

import emcee
from cosmoHammer import MpiCosmoHammerSampler
from cosmoHammer import LikelihoodComputationChain
from cosmoHammer import CosmoHammerSampler
from cosmoHammer.util import Params

from functions import *
from ann_input import *
from functions_mcmc import *
from mcmc_input import *

model = load_model(mod_names)

def in_bounds(params, bounds):
    return all([bounds[param][0] <= val <= bounds[param][1] for param, val in zip(bounds.keys(), params)])

def callback(xk, convergence):
    print(f"Iteration: {callback.iteration}, Parameters: {xk}")
    callback.iteration += 1

def init_guesses(data,nbins,flag='mean'):
    starting_guesses=np.empty([nwalkers,ndim])
    if flag=='opt':
        '''Starting from optimized value'''
        callback.iteration = 0
        print("Optimizing prior...")
        nll = lambda *args: -log_likelihood(*args)
        bnds = ((0.073, 5.99), (10, 200), (1.12,40.32))
        result = opt.differential_evolution(nll, bounds=bnds, args=(data, nbins),callback=callback,maxiter=200)
        print ("Result of optimization: ",result)
        
        print("Starting from optimized values")
        #factors of randn here are std/2 for each param
        starting_guesses[:,0]=[result['x'][0]+0.86*np.random.randn(1) for i in range(nwalkers)] 
        starting_guesses[:,1]=[result['x'][1]+27.3*np.random.randn(1) for i in range(nwalkers)]
        starting_guesses[:,2]=[result['x'][2]+np.abs(5.98*np.random.randn(1)) for i in range(nwalkers)]

    elif flag=='mean':
        '''Starting from mean locations'''
        print("Starting from mean")
        starting_guesses[:,0]=[starting[0][0]+0.073*np.random.randn(1) for i in range(nwalkers)]
        starting_guesses[:,1]=[starting[0][1]+2.73*np.random.randn(1) for i in range(nwalkers)]
        starting_guesses[:,2]=[starting[0][2]+0.598*np.random.randn(1) for i in range(nwalkers)]
    return starting_guesses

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

class Core_Module(object):
    def __init__(self,model_name):
        self.model=ks.models.load_model(model_name)

    def __call__(self,ctx):
        par=ctx.getParams()

        ctx.add('params',par)

        params = np.array([i for i in par])
        params=par_mcmc(params)
        params = np.reshape(params, (1, len(par.keys)))

        pred=model.predict(params, verbose=0).reshape([1,10])
        pred=10*inv_tr2(pred)

        model_th=np.array(pred)
        model_th=model_th.reshape([1,5])
        # print(model_th)
        # print(params)

        ctx.add("model_th",model_th)


    @staticmethod
    def setup():
        print("Core is done!")


class Likelihood_Module(object):
    def __init__(self,data,nbins):
        self.data= data
        noise=(data/np.sqrt(nbins))
        eye = np.eye(len(data))
        if np.sum(nbins) != 0.:
            cov = abs(data ** 2) / nbins
            cov = cov + np.abs(noise)
            cov = eye * cov
            cov_inv = np.linalg.inv(cov)

        else:
            cov = np.abs(noise)
            cov = eye * cov
            cov_inv = np.linalg.inv(cov)

        self.div = 1.0
        self.cov = cov
        self.cov_inv = cov_inv
    #GAUSSIAN LIKELIHOOD
    # def computeLikelihood(self,ctx):
    #     model_th=ctx.get('model_th')
    #     diff=np.subtract(model_th,self.data).reshape([1,5])
    #     logl=-np.dot(diff,np.dot(self.cov_inv,diff.T))/2.
    #     return logl

    #MSE LIKELIHOOD
    # def computeLikelihood(self, ctx):
    #     model_th = ctx.get('model_th')
    #     diff = np.subtract(model_th, self.data).reshape([1, -1])
    #     mse = np.mean(np.dot(self.cov_inv,diff.T))
    #     logl = -mse / 2.0
    #     return logl
    # #OG RMSE LIKELIHOOD
    # def computeLikelihood(self, ctx):
    #     model_th = ctx.get('model_th')
    #     diff = np.subtract(model_th, self.data).reshape([1, -1])
    #     rmse = np.sqrt(np.mean(np.square(diff)))
    #     logl = -rmse / 2.0
    #     return logl
    #RMSE LIKELIHOOD
    def computeLikelihood(self, ctx):
        model_th = ctx.get('model_th')
        diff = np.subtract(model_th, self.data).reshape([1, -1])
        rmse = np.sqrt(np.mean(np.square(np.dot(self.cov_inv,diff.T))))
        logl = -rmse / 2.0
        return logl.item()
    
    
    @staticmethod
    def setup():
        print("Likelihood setup done!")

class RunMCMC:
    """ sampler & MPI sampler class """

    def __init__(self, prior, data, nbins, model, noise=0., div=1.0, like_func='n'):
        """
        :param data: load your data
        :param nbins: number of k-modes in powerspectrum OR
         number of triangle contributions in bispectrum (for covariance matrix)
        :param noise: system noise, e.g. SKA, MWA noise response (if any), default 0.0,
        :param div: likelihood normalization factor, default 1.0,
        :param like_func: choose between complex likelihood function (use 'c'), and normal function (use 'n')
        prefer complex likelihood for bispectrum
        """
        self.params=prior
        chain = LikelihoodComputationChain(min=self.params[:, 1], max=self.params[:, 2])
        chain.params = prior
        if like_func == 'n':
            chain.addLikelihoodModule(Likelihood_Module(data,nbins))
        else:
            chain.addLikelihoodModule(ComplexLikeModule(data, nbins, noise, div))
        self.chain = chain


    def load_model(self, load_model=mod_names, name='pk'):

        """
        :param load_model: load your own model, (give the path)
        :param name: name for data, ('pk','bk')==>for powerspectrum, bispectrum
        :param norm: rescale used in the training
        """
        self.name = name
        self.chain.addCoreModule(Core_Module(load_model))
        self.chain.setup()


    def sampler(self, walker_ratio, burnin, samples, num, threads=-1):
        """
            :param walker_ratio:  the ratio of walkers and the count of sampled parameters
            :param burnin: burin iterations
            :param samples: no. of sample iterations
            :param num: number to put in output files e.g: string(name+num)=Pk_1,Bk_1
            :param threads: no. of cpu threads

            self.chain.setup()
            print("find best fit point")
            pso = MpiParticleSwarmOptimizer(self.chain, params[:, 1], params[:, 2])
            psoTrace = np.array([pso.gbest.position.copy() for _ in pso.sample()])
            params[:, 0] = pso.gbest.position
        """


        sampler = CosmoHammerSampler(
            params=self.params,
            likelihoodComputationChain=self.chain,
            filePrefix='%s' % self.name + '%d' % num,
            walkersRatio=walker_ratio,
            burninIterations=burnin,
            sampleIterations=samples, threadCount=threads)


        print("started sampling:")
        start = time.time()
        sampler.startSampling()
        end = time.time()
        tics = end - start
        print("The time taken %.2f sec. done!" % tics)
        print('Done!')

