import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras as ks
from keras.callbacks import ModelCheckpoint
from keras.callbacks import EarlyStopping
import matplotlib as mpl
import matplotlib.pyplot as plt
import tensorflow as tf
from ann_input import *
from sklearn.metrics import *
import time
from tqdm import tqdm
import os
model=ks.models.Sequential()
dense=ks.layers.Dense

params=np.loadtxt('data/params_silva')
params[:,0]=[p*0.0073 for p in params[:,0]]
means=[np.mean(params[:,0]),np.mean(params[:,1]),np.mean(params[:,2])]
stds=[np.std(params[:,0]),np.std(params[:,1]),np.std(params[:,2])]

def par_tr_std_sc(par):
    return (par-np.mean(par))/np.std(par)

def par_mcmc(par):
    return (par-means)/stds

def tr(data):
    data[:,5:]=data[:,5:]/100
    return data

#returns [0:4] binary sign info and [5:] dpk/10 with sign
def inv_tr(y):
    c=int(len(y[0])/2)
    data=np.empty(np.shape(y))
    # print("Inv transforming...")
    for i in range(len(y)):
        for j in range(c):
            if np.abs(y[i,j])<0.5:
                data[i,j+c]=-100*np.abs(y[i,j+c])
                data[i,j]=0
            else:
                data[i,j+c]=100*np.abs(y[i,j+c])
                data[i,j]=1
    return data

#just returns dpk/10 with sign incorporated
def inv_tr2(y):
    c=int(len(y[0])/2)
    data=np.empty((len(y),c))
    # print("Inv transforming...")
    for i in range(len(y)):
        for j in range(c):
            if np.abs(y[i,j])<0.5:
                data[i,j]=-100*np.abs(y[i,j+c])
            else:
                data[i,j]=100*np.abs(y[i,j+c])
    return data

def build_model(params_train,pk_train,params_test,pk_test,epochs,
        batch,validation,thres_acc,layers,neurons,dropout,dropout_rate,lr,activ,loss):
    st_f=time.time()
    opt=tf.keras.optimizers.legacy.Adam(learning_rate=lr) #Optimized for M2 mac
    es=EarlyStopping(monitor='val_loss',baseline=None,patience=40,verbose=0,min_delta=0.0001,mode='min',)
    mc=ModelCheckpoint('cross_bestmodel_silva.h5',monitor='val_loss',save_best_only=True,verbose=0)
    model.add(dense(3,input_dim=3,activation='linear'))
    #model.add(dense(28,activation='elu'))
    for i in range(layers):
        model.add(dense(neurons,activation=activ))
    if dropout==True:
        model.add(ks.layers.Dropout(rate=dropout_rate))
    model.add(dense(len(pk_test[0]),activation='linear'))
    
    model.compile(loss=loss,optimizer=opt,metrics=['mean_squared_error',target_mod])
    history=model.fit(params_train,pk_train,validation_split=validation,epochs=epochs,verbose=2,callbacks=[es,mc],batch_size=batch, shuffle=True)
    np.save("cross_history_silva",history.history)
    ks.models.save_model(model,'cross_model_silva.h5')
    # lm=ks.models.load_model('k0_model.h5')
    train_acc=model.evaluate(params_train,pk_train,verbose=0)
    test_acc=model.evaluate(params_test,pk_test,verbose=0)
    print("Training Accuracy is: ",train_acc[1]*100,"\nTesting accuracy is: ", test_acc[1]*100)
    print("Training loss is: ",train_acc[0]*100,"\nTesting loss is: ",test_acc[0]*100)
    tt_f=time.time()-st_f
    print("Training time: ",time.strftime("%H-%M-%S",time.gmtime(tt_f)))
    # make class predictions with the model
    predictions = model.predict(params_test)

    return predictions

def build_model_GPT(params_train, pk_train, params_test, pk_test, epochs,
                batch, validation, thres_acc, layers, neurons, dropout, dropout_rate, lr, activ, loss):
    st_f = time.time()
    opt = tf.keras.optimizers.Adam(learning_rate=lr)  # Optimized for M2 mac

    # EarlyStopping monitors the validation loss by default, but you can set it to monitor 'val_loss' explicitly
    es = EarlyStopping(monitor='val_loss', patience=40, verbose=0, min_delta=0.0001, mode='min')

    # Adjust the file path and add file extension '.h5' for ModelCheckpoint
    mc = ModelCheckpoint('cross_bestmodel_silva.h5', monitor='val_loss', save_best_only=True, verbose=0)

    # Initialize the model
    model.add(dense(neurons, input_dim=params_train.shape[1], activation='linear'))  # Adjusted for dynamic input shape

    # Add hidden layers
    for i in range(layers):
        model.add(dense(neurons, activation=activ))
        if dropout:
            model.add(ks.layers.Dropout(rate=dropout_rate))

    # Output layer
    model.add(dense(pk_train.shape[1], activation='linear'))  # Adjusted for dynamic output shape

    model.compile(loss=loss, optimizer=opt, metrics=['val_loss','loss',target_mod])  # Ensure metrics is a list

    history = model.fit(params_train, pk_train, validation_split=validation, epochs=epochs,
                        batch_size=batch, shuffle=True, callbacks=[es, mc], verbose=1)

    np.save("cross_history_silva.npy", history.history)  # Use .npy extension for saving numpy arrays

    # Save the entire model to a file
    model.save('cross_model_silva.h5')

    # Evaluate the model
    train_loss, train_acc = model.evaluate(params_train, pk_train, verbose=0)
    test_loss, test_acc = model.evaluate(params_test, pk_test, verbose=0)

    print(f"Training Accuracy: {train_acc*100}%\nTesting Accuracy: {test_acc*100}%")
    print(f"Training Loss: {train_loss*100}\nTesting Loss: {test_loss*100}")

    tt_f = time.time() - st_f
    print("Training time: ", time.strftime("%H:%M:%S", time.gmtime(tt_f)))

    # Predictions
    predictions = model.predict(params_test)

    return predictions

# Ensure you define or import all variables and functions (like 'target_mod') used in this function before calling it.

def history_plot(history):
    plt.style.use('classic')
    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['xtick.major.size'] = 8
    mpl.rcParams['xtick.minor.size'] = 4
    mpl.rcParams['xtick.major.width'] = 1.5
    mpl.rcParams['xtick.minor.width'] = 1.2
    mpl.rcParams['ytick.major.size'] = 8
    mpl.rcParams['ytick.minor.size'] = 4
    mpl.rcParams['ytick.major.width'] = 1.5
    mpl.rcParams['ytick.minor.width'] = 1.2
    mpl.rcParams['patch.linewidth'] = 1.8
    mpl.rcParams['axes.linewidth'] = 1.8

    plt.figure(figsize=(13, 4), facecolor='w', edgecolor='w')
    plt.suptitle(r'$\rm Accuracy~\&~Loss$', size=23)
    plt.subplot(1, 2, 1)
    plt.grid(True, lw=1)
    plt.ylim(0,1.2)
    plt.xlim(0, len(history.item().get('val_loss'))+10)
    plt.plot(history.item().get('acc'), color='cyan', lw=2)
    plt.plot(history.item().get('val_acc'), color='magenta',lw=2)
    plt.xticks(size=16)
    plt.yticks(size=16)
    plt.ylabel(r'$\rm Accuracy$', size=18, )
    plt.xlabel(r'$\rm Epochs$', size=18, )

    plt.subplot(1, 2, 2)
    plt.grid(True, lw=1)
    plt.plot(history.item().get('loss'), color='cyan', lw=2)
    plt.plot(history.item().get('val_loss'), color='magenta', lw=2)
    plt.ylabel(r'$\rm Loss$', size=18, color='k', )
    plt.xticks(size=16, color='k', )
    plt.yticks(size=16, color='k')
    #plt.ylim(0, np.max(history.item().get('val_loss'))+10)
    #plt.xlim(0,len(history.item().get('val_loss'))+10)
    plt.xlabel(r'$\rm Epochs$', size=18, color='k')
    plt.legend([r'$\rm Training$', r'$\rm Validation$'], loc='best', prop={'size': 20}, labelcolor='k')
    plt.savefig('accuracy_vs_loss.png', bbox_inches='tight', dpi=300)
    print('Successfully saved the figure at current location')


def r2(y_true, y_pred):
    """
    R^2 (coefficient of determination) regression score function.
    Best possible score is 1.0, lower values are worse.
    Args:
        y_true ([np.array]): test samples
        y_pred ([np.array]): predicted samples
    Returns:
        [float]: R2
     """
    print("R2 score is: ",r2_score(y_true, y_pred))

def rmse(y_true, y_pred):
    """
    Root Mean Square Error
    """
    print("RMSE is: ",np.sqrt(mean_squared_error(y_true, y_pred)))
    return np.sqrt(mean_squared_error(y_true, y_pred))

def nrmse(y_true, y_pred):
    """
    Normalized Root Mean Square Error.
    Args:
        y_true ([np.array]): test samples
        y_pred ([np.array]): predicted samples
    Returns:
        [float]: normalized root mean square error
    """
    print("NRMSE is: ", rmse(y_true, y_pred) / (y_true.max() - y_true.min()))

def history_plot(his_fn='cross_history_silva.npy'):
    # Load the history
    history_array = np.load(his_fn, allow_pickle=True)

    # Access the first (and only) item in the array to get the dictionary
    history_dict = history_array.item()

    # Now you can access the data in the dictionary
    loss = history_dict['loss']
    val_loss = history_dict['val_loss']
    accuracy = history_dict['root_mean_squared_error']
    val_accuracy = history_dict['val_root_mean_squared_error']

    # Continue with your processing...

    # Set the font and font size
    mpl.rcParams['font.family'] = 'Times New Roman'
    mpl.rcParams['font.size']=15

    # Plot training and validation loss
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(loss, label='Training Loss',c='magenta')
    plt.plot(val_loss, label='Validation Loss',c='cyan')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(ls='dotted',lw=0.4)

    # Plot training and validation accuracy
    plt.subplot(1, 2, 2)
    plt.plot(accuracy, label='Training Accuracy',c='magenta')
    plt.plot(val_accuracy, label='Validation Accuracy',c='cyan')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.grid(ls='dotted',lw=0.4)
    plt.tight_layout()
    try:
        os.mkdir('figures')
    except:
        pass
    plt.savefig("figures/history.pdf",bbox_inches='tight',dpi=300)