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

model=ks.models.Sequential()
dense=ks.layers.Dense

def build_model(params_train,pk_train,params_test,pk_test,epochs,
        batch,validation,thres_acc,layers,neurons,dropout,dropout_rate,lr,activ,flag):
    opt=ks.optimizers.Adam(learning_rate=lr)
    es=EarlyStopping(monitor='loss',baseline=None,patience=20,verbose=0,min_delta=0.0001,mode='min',)
    mc=ModelCheckpoint(flag+'_bestmodel',monitor='loss',save_best_only=True,verbose=1)
    model.add(dense(3,input_dim=3,activation='linear'))
    #model.add(dense(28,activation='elu'))
    for i in range(layers):
        model.add(dense(neurons,activation=activ))
    if dropout==True:
        model.add(ks.layers.Dropout(rate=dropout_rate))
    model.add(dense(2,activation='linear'))
    model.compile(loss='mse',optimizer=opt,metrics=target_mod)
    history=model.fit(params_train,pk_train,validation_split=validation,epochs=epochs,verbose=0,callbacks=[es,mc],batch_size=batch, shuffle=False)
    np.save(flag+"_history",history.history)
    ks.models.save_model(model,'model_'+flag+'.h5')
    # lm=ks.models.load_model('k0_model.h5')
    train_acc=model.evaluate(params_train,pk_train,verbose=0)
    test_acc=model.evaluate(params_test,pk_test,verbose=0)
    print("Training Accuracy is: ",train_acc[1]*100,"\n Testing accuracy is: ", test_acc[1]*100)
    print("Training loss is: ",train_acc[0],"\n Testing loss is: ",test_acc[0])
    # make class predictions with the model
    predictions = model.predict(params_test)

    return predictions


def build_test(params_train,pk_train,params_test,pk_test,layers,lr,act_func,flag,epochs=1000,batch=20,validation=0.3,thres_acc=0.99, neurons=100):
    opt=ks.optimizers.Adam(learning_rate=lr)
    es=EarlyStopping(monitor='acc',baseline=None,patience=50,verbose=0,min_delta=0.0001,mode='max',)
    mc=ModelCheckpoint('bestmodel',monitor='acc',save_best_only=True,verbose=0)
    model.add(dense(1000,input_dim=3,activation=act_func))
    for i in range(layers):
        model.add(dense(100,activation=act_func))
    model.add(dense(6,activation='linear'))
    model.compile(loss='mse',optimizer=opt,metrics=['acc'])
    history=model.fit(params_train,pk_train,validation_split=validation,epochs=epochs,verbose=0,callbacks=[es,mc],batch_size=batch)
    np.save("histories/history_"+str(flag),history.history)
    ks.models.save_model(model,'models/model_'+str(flag)+'.h5')
    train_acc=model.evaluate(params_train,pk_train,verbose=0)
    test_acc=model.evaluate(params_test,pk_test,verbose=0)
    fn=open('accuracy_log','a')
    fn.write(str(flag)+'\t'+str(train_acc)+'\t'+str(test_acc)+'\n')
    fn.close()

def save_to_file(data,label):
    if label=='predictions':
        fn_p= open("predictions","w")
        for el in data:
            np.savetxt(fn_p,[el], delimiter="\t")
        fn_p.truncate()
        fn_p.close()
        print("\n Predictions saved to file! \n")
    elif label=='pk_test':
        fn_pk=open("pk_test",'w')
        for el in data:
            np.savetxt(fn_pk,[el], delimiter="\t")
        fn_pk.truncate()
        fn_pk.close()
        print("\n Power-spectrum test set saved to file. \n")
    elif label=='params_test':
        fn_params=open("params_test",'w')
        for el in data:
            np.savetxt(fn_params,[el], delimiter="\t")
        fn_params.truncate()
        fn_params.close()
        print("\n Parameters test set saved to file. \n")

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