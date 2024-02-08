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
import struct 

model=ks.models.Sequential()
dense=ks.layers.Dense

def float_to_binary(num):
    # Pack the float into bytes
    packed = struct.pack('!f', num)
    
    # Convert bytes to integer
    integer_representation = int.from_bytes(packed, 'big')
    
    # Convert the integer to binary
    binary_representation = bin(integer_representation)[2:]
    if num>0:
        binary_representation='0'+binary_representation
    if len(binary_representation)<32:
        binary_representation='0'+binary_representation
    return binary_representation
def hamming_encode(binary_number):
    # Calculate the Hamming code
    ham_code = ''
    for i in range(len(binary_number)):
        if i % 2 == 0:
            ham_code += binary_number[i]
        else:
            ham_code += str((int(binary_number[i]) + 1) % 2)
    return ham_code

def hamming_decode(ham_code):
    # Calculate the original binary number
    binary_number = ''
    for i in range(len(ham_code)):
        if i % 2 == 0:
            binary_number += ham_code[i]
        else:
            binary_number += str((int(ham_code[i]) - 1) % 2)
    return binary_number

def binary_to_float(binary):
    # Convert binary to integer
    while len(binary)<32:
        binary='0'+binary
    integer_representation = int(binary, 2)
    
    # Convert the integer to bytes
    packed = integer_representation.to_bytes((integer_representation.bit_length() + 7) // 8, 'big')
    
    # Unpack the bytes into a float
    float_number = struct.unpack('!f', packed)[0]
    
    return float_number

def tr(data):
    ham_list=np.empty((len(data),32*len(data[0])))
    for i in tqdm(range(len(data))):
        ham_str=''
        for j in range(len(data[0])):
            float_number=data[i,j]
            binary_number=float_to_binary(float_number)
            ham_cd=hamming_encode(binary_number)
            ham_str=ham_str+ham_cd
        ham_list[i]=list(ham_str)
    return ham_list

def inv_tr(ham):
    data=np.empty((len(ham),int(len(ham[0])/32)))
    for i in range(len(ham)):
        for j in range(len(ham[0])):
            if np.abs(ham[i,j])<0.5:
                ham[i,j]=0
            else:
                ham[i,j]=1
    for i in tqdm(range(len(ham))):
        sep=''
        binary_list=[]
        c=0
        while c<len(ham[0]):
            binary_str=sep.join([str(int(h)) for h in ham[i,c:c+32]])
            c=c+32
            ham_dcd=hamming_decode(binary_str)
            fl=binary_to_float(ham_dcd)
            binary_list.append(fl)
        data[i]=binary_list
    return data

def build_model(params_train,pk_train,params_test,pk_test,epochs,
        batch,validation,layers,neurons,dropout,dropout_rate,lr,activ,loss):
    st_f=time.time()
    opt=ks.optimizers.Adam(learning_rate=lr)
    es=EarlyStopping(monitor='accuracy',baseline=None,patience=20,verbose=0,min_delta=0.0001,mode='max')
    mc=ModelCheckpoint('sign_bestmodel',monitor='accuracy',save_best_only=True,verbose=0)
    model.add(dense(3,input_dim=3,activation='linear'))
    for i in range(layers):
        model.add(dense(neurons,activation=activ))
    if dropout==True:
        model.add(ks.layers.Dropout(rate=dropout_rate))
    model.add(dense(len(pk_test[0]),activation='sigmoid'))
    
    model.compile(loss=loss,optimizer=opt,metrics='accuracy')
    history=model.fit(params_train,pk_train,validation_split=validation,epochs=epochs,verbose=0,callbacks=[es,mc],batch_size=batch, shuffle=False)
    np.save("sign_history",history.history)
    ks.models.save_model(model,'sign_model.h5')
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
