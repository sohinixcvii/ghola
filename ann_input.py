'''Input file for ANN based emulator. Initializes variables. Change this file to implement global changes'''
from tensorflow import keras
import keras_tuner
#Data paths
path= 'data/' #path to input and output data directory
npk_p=path+'cross_pk'
k_p=path+'cross_k'
n_p=path+'cross_nbins'
params_p=path+'LH_sorted'
dpk_p=path+'cross_dpk_sorted'

#General specs
test_frac=0.1
val_frac=0.2
train_epochs=50
target='loss'
# target=keras_tuner.Objective('root_mean_squared_error',direction='min') #target of optimization, ['accuracy','loss']

#Hyperparameter optimization
kmode=0 #int value, kmode index/index array
mod_name= 'cross_mod_BAYESOPT' #model name to save files with
tuner_choice= 'BayesOpt' #Which tuner to use. 'HyperBand' or 'BayesOpt'
layer_range=[1,64] #search space for number of layers [min,max]
neuron_range=[16,256] #search space for number of neurons [min,max]
lr_range=[1e-8,1e-2] #search space for learning rate [min,max]
drop_rate_range=[0.1,0.5] #search space for dropout rate [min,max]
activ_range=['relu','elu','softmax','exponential','linear'] #list of activation functions to consider in search

#hyper parameters (from HPO results):
#target_mod='loss'
target_mod=keras.metrics.RootMeanSquaredError() #target of build_model function
HP={'num_layers_0':38,
'units_0':60,
'activation_0':'elu',
'dropout rate_0':0.493813736622854,
'dropout_0':1,
'lr_0':0.000150201085053773,
'Score_0':0.0283068542679151,



'num_layers_1':51,
'units_1':112,
'activation_1':'softmax',
'dropout rate_1':0.383713249654953,
'dropout_1':1,
'lr_1':0.00370359787754248,
'Score_1':0.0142369552825888,



'num_layers_2':11,
'units_2':200,
'activation_2':'linear',
'dropout rate_2':0.30090919801651,
'dropout_2':1,
'lr_2':0.000156817398138215,
'Score_2':0.00551639342059692,



'num_layers_3':1,
'units_3':208,
'activation_3':'relu',
'dropout rate_3':0.5,
'dropout_3':1,
'lr_3':0.01,
'Score_3':0.0681078458825747
}   