#!/usr/bin/env python
# coding: utf-8

# In[1]:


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

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


# In[2]:


prior= Params(('Mhmin',[744.0,10.0,821.0,0.5]),
              ('Nion', [117,10.234279,199.76572,0.2]),
              ('Rmfp',[6.0,5.0,9.48,0.02]))
#peak, min., max., jump


# In[3]:


class Core_Module(object):
    def __init__(self,model_name):
        self.model=ks.models.load_model(model_name)

    def __call__(self,ctx):
        par=ctx.getParams()

        ctx.add('params',par)

        params = np.array([i for i in par])

        params = np.reshape(params, (1, len(par.keys)))
        sd=MinMaxScaler(feature_range=(0,1))
        sd.fit(params)

        k0_m = ks.models.load_model('k0_model.h5')
        k1_m = ks.models.load_model('k1_model.h5')
        k2_m = ks.models.load_model('k2_model.h5')
        k3_m = ks.models.load_model('k3_model.h5')
#         k4_m = ks.models.load_model('k4_model.h5')
#         k5_m = ks.models.load_model('k5_model.h5')


        params=sd.transform(params)

        k0=k0_m.predict(params)
        k1=k1_m.predict(params)
        k2=k2_m.predict(params)
        k3=k3_m.predict(params)
#         k4=k4_m.predict(params)
#         k5=k5_m.predict(params)

        k0_th= 10*np.log(k0[:,1]) if k0[:,0]>0.5 else -1*10*np.log(k0[:,1])
        k1_th= 10*np.log(k1[:,1]) if k1[:,0]>0.5 else -1*10*np.log(k1[:,1])
        k2_th= 10*np.log(k2[:,1]) if k2[:,0]>0.5 else -1*10*np.log(k2[:,1])
        k3_th= 10*np.log(k3[:,1]) if k3[:,0]>0.5 else -1*10*np.log(k3[:,1])
#         k4_th= 20*np.log(k4[1]) if k4[0]>0.25 else -1*20*np.log(k4[1])
#         k5_th= 20*np.log(k5[1]) if k5[0]>0.25 else -1*20*np.log(k5[1])

        model_th=np.array([k0_th,k1_th,k2_th,k3_th])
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


    def load_model(self, load_model='k0_model.h5', name='pk'):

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


err=np.loadtxt('data/cross_er',usecols=(0,1,2,3))
pk=np.loadtxt('data/pk_test',usecols=(0,1,2,3))
nbins=np.loadtxt('data/cross_nbins')
params_test=np.loadtxt('data/params_test')
nbins=nbins[[0,1,2,3]]
i=input("Enter the index: ")
i=[int(i)]
fn_t=pk[i]
print("True parameters are: ",params_test[i])


# In[ ]:


for el in range(len(i)):
    sampler=RunMCMC(prior=prior,data=fn_t[el],nbins=nbins,model='pk')
    sampler.load_model()
    sampler.sampler(walker_ratio=2,burnin=0,samples=100,num=i[el])


# In[7]:


# mpl.rcParams['figure.facecolor']='white'

# data=np.loadtxt('pk'+str(i[0])+'.out') #sample saved with name 'model num.out'

# truth = params_test[i,0]

# c = ChainConsumer()
# c.add_chain(data[:,0], parameters=[r"$M_{(h, {\rm min})}: %f \t N_{ion}: %f \t R_{mfp}: %f $"],
#                 name='CV+Noise',color='#F28482')
# c.configure(label_font_size=18,linestyles='-',linewidths=2, tick_font_size=18,shade_alpha=1, )
# c.configure_truth(color='k', ls=":", lw=1.5)
# # plt.text(56.1,200,'truth: '+'{:.2f}'.format(truth[0])+'\n walkers: 4 \n samples: 1000 \n step size: 0.01',fontsize=10,bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 5})

# fig = c.plotter.plot(truth=truth)
# fig.set_size_inches(5 + fig.get_size_inches())
# # plt.savefig('plot_'+'{:.2f}'.format(truth[0])+'_emulated.png',bbox_inches='tight',dpi=300)


# In[ ]:


# In[4]:


# plt.figure(figsize=(10,10))
# data=np.loadtxt('pk172.out')
# # plt.xlim([39,43])
# # plt.axvline(41.044,c='cyan')
# # plt.axvline(40.26,c='black')
# mpl.rcParams['text.usetex']=True
# mpl.rcParams['font.size']=28
# #plt.text(120.7,190,'truth: '+'{:.2f}'.format(truth[0])+'\n walkers: 4 \n samples: 1000 \n step size: 0.01',fontsize=10,bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 5})
# n,bins,patches=plt.hist(data[:,0],bins=100,color='#ffffff')
# centres=0.5*(bins[1:]+bins[:-1])
# plt.plot(centres,n,c='#F28482',lw=3.0)
# m=np.argmax(n)
# plt.title('$M_{hmin} ( 10^{10} M_{\odot}) $= '+'{:.3f}'.format(bins[m]))
# # plt.axvline(truth,c='k',ls='dotted')
# plt.xlabel('$M_{hmin} (10^{10} M_{\odot})$')
# plt.ylabel('Counts')
# #plt.savefig('plot_'+'{:.2f}'.format(truth[0])+'_emulated_hist.png',bbox_inches='tight')
# plt.show()


# In[ ]:


# import numpy as np
# from chainconsumer import ChainConsumer
# import matplotlib.pyplot as plt
# import matplotlib as mpl
# mpl.rcParams['figure.facecolor']='white'

# data=np.loadtxt('pk'+str(i[0])+'.out') #sample saved with name 'model num.out'

# truth = params_test[i[0]]

# c = ChainConsumer()
# c.add_chain(data[:,0], parameters=[r"$M_{(h, {\rm min})}(\rm 10^{10} M_\odot)$"],
#                 name='CV+Noise',color='#F28482')
# c.configure(label_font_size=18,linestyles='-',linewidths=2, tick_font_size=18,shade_alpha=1, )
# c.configure_truth(color='k', ls=":", lw=1.5)
# # plt.text(56.1,200,'truth: '+'{:.2f}'.format(truth[0])+'\n walkers: 4 \n samples: 1000 \n step size: 0.01',fontsize=10,bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 5})

# fig = c.plotter.plot(truth=truth)
# fig.set_size_inches(5 + fig.get_size_inches())
# plt.savefig('plot_'+'{:.2f}'.format(truth[0])+'_emulated.png',bbox_inches='tight',dpi=300)
