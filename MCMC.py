import numpy as np

from chainconsumer import ChainConsumer
from cosmoHammer import MpiCosmoHammerSampler
from cosmoHammer import LikelihoodComputationChain
from cosmoHammer import CosmoHammerSampler
from cosmoHammer.util import Params

from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras as ks

#import MCMC_CosmoHammer as mcmc
import time
import os

import matplotlib.pyplot as plt
import matplotlib as mpl

from ann_input import *

st=time.time()
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


# In[2]:


prior= Params(('Mhmin',[4.56,0.073,5.99,0.073]),
              ('Nion', [117,10.0,200,0.2]),
              ('Rmfp',[6.0,1.12,40.32,1.0]))
#peak, min., max., jump


# In[3]:


class Core_Module(object):
    def __init__(self,model_name):
        self.model=ks.models.load_model(model_name)

    def __call__(self,ctx):
        par=ctx.getParams()

        ctx.add('params',par)

        params = np.array([i for i in par])
        params=np.log10(params)
        params = np.reshape(params, (1, len(par.keys)))
        

        sign_m = ks.models.load_model('sign_model.h5')
        amp_m = ks.models.load_model('amp_model.h5')

        sign=sign_m.predict(params).reshape([1,4])
        amp=amp_m.predict(params).reshape([1,4])
        for t in range(len(sign)):
            if sign[:,t]>0.5:
                amp[:,t]=amp[:,t]
            else:
                amp[:,t]=-1*amp[:,t]

        model_th=np.array(amp)
        model_th=model_th.reshape([1,4])

        ctx.add("model_th",model_th)


    @staticmethod
    def setup():
        print("Core is done!")


# In[17]:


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

    def computeLikelihood(self,ctx):
        model_th=ctx.get('model_th')
        diff=np.subtract(model_th,self.data).reshape([1,4])
        logl=-np.dot(diff,np.dot(self.cov_inv,diff.T))/2.
        return logl

    @staticmethod
    def setup():
        print("Likelihood setup done!")


# In[18]:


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


    def load_model(self, load_model='amp_model.h5', name='pk'):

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


# In[4]:


pk=np.loadtxt(npk_p,usecols=(0,1,2,3))
pk=pk/1000
nbins=np.loadtxt(path+'nbins')
params_test=np.loadtxt(params_p,delimiter=',')
params_test[:,0]=[p*0.0073 for p in params_test[:,0]]
nbins=nbins[[0,1,2,3]]
# i=input("Enter the index: ")
i=np.random.randint(low=0,high=7200,size=3)
fn_t=pk[i]
print("Chosen indices: ",i)
print("True parameters are: ",params_test[i])


# In[ ]:


for el in range(len(i)):
    st_l=time.time()
    sampler=RunMCMC(prior=prior,data=fn_t[el],nbins=nbins,model='pk')
    sampler.load_model()
    sampler.sampler(walker_ratio=2,burnin=0,samples=10000,num=i[el])
    tt_l=time.time()-st_l
    print("Time taken for loop ",i[el],":",time.strftime("%H-%M-%S",time.gmtime(tt_l)))

tt=time.time()-st
print("Total time taken: ",time.strftime("%H-%M-%M",time.gmtime(tt)))
