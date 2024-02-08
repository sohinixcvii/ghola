	'''Input file for ANN based emulator. Initializes variables. Change this file to implement global changes'''
from tensorflow import keras
import keras_tuner
from keras import backend as K

def root_mean_squared_error(y_true, y_pred):
        return K.sqrt(K.mean(K.square(y_pred - y_true)))

def n_rmse(y_true,y_pred):
    return root_mean_squared_error(y_true,y_pred)/(K.max(y_true)-K.min(y_pred))

#Data paths
path= 'data/' #path to input and output data directory
dpk_p=path+'cross_dpk'
k_p=path+'k'
n_p=path+'nbins'
#params_p=path+'parameters'
params_p=path+'parameters'
#General specs
test_frac=0.1
val_frac=0.2
train_epochs=30
target='accuracy'
#'loss'
# target=keras_tuner.Objective('root_mean_squared_error',direction='min') #target of optimization, ['accuracy','loss']

#Hyperparameter optimization
# kmode=0 #int value, kmode index/index array
dir_name='HPO_res_sign'
mod_name='sign' #model name to save files with
tuner_choice= 'BayesOpt' #Which tuner to use. 'HyperBand' or 'BayesOpt'
layer_range=[1,64] #search space for number of layers [min,max]
neuron_range=[16,256] #search space for number of neurons [min,max]
lr_range=[1e-8,1e-2] #search space for learning rate [min,max]
drop_rate_range=[0.1,0.5] #search space for dropout rate [min,max]
activ_range=['relu','elu','softmax','exponential','linear'] #list of activation functions to consider in search

#hyper parameters (from HPO results):
#target_mod='loss'
target_mod=keras.metrics.RootMeanSquaredError() #target of build_model function
HP={'num_layers_sign':64,
'units_sign':172,
'activation_sign':'relu',
'dropout rate_sign':0.4713945118704034,
'dropout_sign':True,
'lr_sign':8.455907782847513e-06,
'loss_sign': 'mse',


'num_layers_amp':27,
'units_amp':160,
'activation_amp':'softmax',
'dropout rate_amp':0.,
'dropout_amp':False,
'lr_amp':0.0022678651331913663,
# 'loss_amp':n_rmse
# 'loss_amp':root_mean_squared_error
'loss_amp':'mse'
#'loss_amp':'categorical_crossentropy'
}
