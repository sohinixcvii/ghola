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
from functions import *
from ann_input import *

import numpy as np
from chainconsumer import ChainConsumer
import matplotlib.pyplot as plt
import matplotlib as mpl

st=time.time()
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


# In[2]:


prior= Params(('Mhmin',[2.95,0.073,5.99,0.17510470007707432]),  #starts from mean and takes steps=0.1*std
              ('Nion', [109.95,10.0,200,5.46580897393805]),
              ('Rmfp',[20.71,1.12,40.32,1.12]))
#peak, min., max., jump


# In[3]:

model = ks.models.load_model('cross_model.h5')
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
        pred=inv_tr2(pred)

        model_th=np.array(pred)
        model_th=model_th.reshape([1,5])
        # print(model_th)
        # print(params)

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


    def load_model(self, load_model='cross_model.h5', name='pk'):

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

print("Attempting RMSE likelihood for silva et al")
pk=np.loadtxt('data/data_amp_total_silva')
nbins=np.loadtxt('data/nbins')
params_test=np.loadtxt('data/params_silva')
params_test[:,0]=[p*0.0073 for p in params_test[:,0]]
# nbins=nbins[[2,3,4,5,6]]
# i=input("Enter the index: ")
# i=[int(i)]
i=[6589,5716,5782,3844,6853,3089,7190]
# i=[np.random.randint(low=0,high=6828,size=1)]
#i=np.random.randint(low=0,high=7200,size=1)
fn_t=pk[i]
print("Chosen indices: ",i)
print("True parameters are: ",params_test[i])
print("True pk is: ",fn_t)

s=2000
w=6
print("Number of steps: ",s,"\n Number of walkers: ",w)
# s=input("Enter number of steps: ")
# w=input("Enter number of walkers: ")
# s=int(s)
# w=int(w)

for el in range(len(i)):
    st_l=time.time()
    sampler=RunMCMC(prior=prior,data=fn_t[el],nbins=nbins,model='pk')
    sampler.load_model()
    sampler.sampler(walker_ratio=w,burnin=0,samples=s,num=i[el])
    tt_l=time.time()-st_l
    print("Time taken for loop ",i[el],":",time.strftime("%H-%M-%S",time.gmtime(tt_l)))

# for m in i:
#     mcmc_op=np.loadtxt('pk'+str(m)+'.out',skiprows=0.1*s*w) #sample saved with name 'model num.out'
#     truth = params_test[m]
#     mpl.rcParams['figure.facecolor']='white'

#     c = ChainConsumer()
#     c.add_chain(mcmc_op, parameters=[r"$M_{(h, {\rm min})}(\rm 10^{10} M_\odot)$",r'Nion',r'Rmfp'],
#                     name='CV+Noise',color='#F28482')
#     c.configure(label_font_size=18,linestyles='-',linewidths=2, tick_font_size=18,shade_alpha=1, )
#     c.configure_truth(color='k', ls=":", lw=1.5)

#     fig = c.plotter.plot(truth=truth)
#     fig.set_size_inches(5 + fig.get_size_inches())
#     plt.savefig('im_'+str(m)+'_V4.png',bbox_inches='tight',dpi=100)

