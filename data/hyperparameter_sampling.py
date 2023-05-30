import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import qmc
from skopt.sampler import Lhs


def sampling(max_layers=10,min_lr=0.001,max_lr=1.0):
    layers=np.arange(1,max_layers,1,dtype='int')
    lr=np.linspace(min_lr,max_lr,100,dtype='float')
    act_func=['elu','linear', 'sigmoid', 'relu', 'tanh']

    lhs=Lhs(lhs_type='classic')
    x=lhs.generate(dimensions=[layers,lr,act_func],n_samples=100)
    # print(x[2])
    # samp=x[2]
    # index_m=np.where(mhmin==samp[0])
    # index_r=np.where(rmfp==samp[2])
    #
    # print("mass ",samp[0]," found at ",index_m)
    # print("lenth ",samp[2]," found at ",index_r)

    fn=open("data/LH_hyperparameters",'w+')

    fn.write("flag \t layers \t learning_rate \t activation_function \n")
    i=0
    for el in x:
        fn.write(str(i)+'\t'+str(el[0])+"\t"+str(el[1])+"\t"+str(el[2])+"\n")

    fn.truncate()
    fn.close()

    return layers,lr,act_func
