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
dpk_p=path+'data_sign_silva_total'
k_p=path+'k'
n_p=path+'nbins'
#params_p=path+'parameters'
params_p=path+'params_silva'
#General specs
test_frac=0.1
val_frac=0.2
train_epochs=30
target='loss'
# target=keras_tuner.Objective('root_mean_squared_error',direction='min') #target of optimization, ['accuracy','loss']

#Hyperparameter optimization
# kmode=0 #int value, kmode index/index array
dir_name='HPO_silva_cross'
mod_name='silva' #model name to save files with
tuner_choice= 'HyperBand' #Which tuner to use. 'HyperBand' or 'BayesOpt'
layer_range=[1,64] #search space for number of layers [min,max]
neuron_range=[16,256] #search space for number of neurons [min,max]
lr_range=[1e-8,1e-2] #search space for learning rate [min,max]
drop_rate_range=[0.1,0.5] #search space for dropout rate [min,max]
activ_range=['relu','elu','softmax','exponential','linear'] #list of activation functions to consider in search

#hyper parameters (from HPO results):
#target_mod='loss'
target_mod=keras.metrics.RootMeanSquaredError() #target of build_model function
'''Old params'''
# HP={'num_layers':11,
# 'units':188,
# 'activation':'relu',
# 'dropout rate':0.4705509667836242,
# 'dropout':True,
# 'lr':0.0021456397090001272,
# 'loss': 'mse',
# }

'''New params'''
HP={'num_layers':52,
'units':72,
'activation':'elu',
'dropout rate':0.15792182365059726,
'dropout':False,
'lr':2.0235139125441807e-05,
'loss': 'mse',
}