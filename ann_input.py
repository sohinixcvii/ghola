'''Input file for ANN based emulator. Initializes variables. Change this file to implement global changes'''
from tensorflow import keras
import keras_tuner
from keras import backend as K

#Data paths
path= 'data/' #path to input and output data directory
dpk_p=path+'dpk_ham'
k_p=path+'k'
n_p=path+'nbins'
params_p=path+'parameters'

#General specs
test_frac=0.1
val_frac=0.2
train_epochs=50
target='binary_accuracy'
#'loss'
# target=keras_tuner.Objective('root_mean_squared_error',direction='min') #target of optimization, ['accuracy','loss']

#Hyperparameter optimization
# kmode=0 #int value, kmode index/index array
dir_name='HPO_hamming'
mod_name='hamming_2' #model name to save files with
tuner_choice= 'BayesOpt' #Which tuner to use. 'HyperBand' or 'BayesOpt'
layer_range=[1,64] #search space for number of layers [min,max]
neuron_range=[16,512] #search space for number of neurons [min,max]
lr_range=[1e-8,1e-2] #search space for learning rate [min,max]
drop_rate_range=[0.1,0.5] #search space for dropout rate [min,max]
activ_range=['relu','elu','linear'] #list of activation functions to consider in search

#hyper parameters (from HPO results):
target_mod='loss'
# target_mod=keras.metrics.RootMeanSquaredError() #target of build_model function
HP={'num_layers':43,
'units':308,
'activation':'elu',
'dropout rate':0.4220271287293601,
'dropout':True,
'lr':0.000643981016283461,
'loss': 'mse',
}
