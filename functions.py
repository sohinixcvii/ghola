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

model=ks.models.Sequential()
dense=ks.layers.Dense

def tr(data):
    y=data/10
    sign=np.empty(np.shape(data))
    print("Transforming...")
    for i in tqdm(range(len(data))):
        for j in range(len(data[0])):
            if data[i,j]<0:
                sign[i,j]=0
            else:
                sign[i,j]=1
    return sign,y

def inv_tr(sign,y):
    data=np.empty(np.shape(sign))
    print("Inv transforming...")
    for i in tqdm(range(len(sign))):
        for j in range(len(sign[0])):
            if np.abs(sign[i,j])<0.5:
                data[i,j]=-10*np.abs(y[i,j])
            else:
                data[i,j]=10*np.abs(y[i,j])
    return data

def build_model(params_train,pk_train,params_test,pk_test,epochs,
        batch,validation,thres_acc,layers,neurons,dropout,dropout_rate,lr,activ,loss,type):
    st_f=time.time()
    opt=ks.optimizers.Adam(learning_rate=lr)
    if type=='sign':
        es=EarlyStopping(monitor='accuracy',baseline=None,patience=20,verbose=0,min_delta=0.0001,mode='max',)
        mc=ModelCheckpoint('sign_bestmodel',monitor='accuracy',save_best_only=True,verbose=0)
    else:  
        es=EarlyStopping(monitor='loss',baseline=None,patience=20,verbose=0,min_delta=0.0001,mode='min',)
        mc=ModelCheckpoint('cross_bestmodel',monitor='loss',save_best_only=True,verbose=0)
    model.add(dense(3,input_dim=3,activation='linear'))
    #model.add(dense(28,activation='elu'))
    for i in range(layers):
        model.add(dense(neurons,activation=activ))
    if dropout==True:
        model.add(ks.layers.Dropout(rate=dropout_rate))
    model.add(dense(len(pk_test[0]),activation='linear'))
    
    if type=='sign':
        model.compile(loss=loss,optimizer=opt,metrics='accuracy')
        history=model.fit(params_train,pk_train,validation_split=validation,epochs=epochs,verbose=0,callbacks=[es,mc],batch_size=batch, shuffle=False)
        np.save("sign_history",history.history)
        ks.models.save_model(model,'sign_model.h5')
    else:
        model.compile(loss=loss,optimizer=opt,metrics=target_mod)
        history=model.fit(params_train,pk_train,validation_split=validation,epochs=epochs,verbose=0,callbacks=[es,mc],batch_size=batch, shuffle=False)
        np.save("cross_history",history.history)
        ks.models.save_model(model,'cross_model.h5')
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
