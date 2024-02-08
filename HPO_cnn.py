import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense
from bayes_opt import BayesianOptimization
from ann_input import *
import time
from functions import *

def acc(true,pred):
    corr=0
    if np.shape(true)!=np.shape(pred):
        print("Shape mismatch! Quitting!")
        return 0
    for i in range(len(true)):
        for j in range(len(true[0])):
            if true[i,j]==pred[i,j]:
                corr=corr+1
    ac=corr/(len(true)*len(true[0]))
    return ac

st=time.time()
# Define your input and output data
X = np.loadtxt(params_p)
X[:,0]=[0.0073*p for p in X[:,0]]
X=np.log10(X)
y = np.loadtxt(dpk_p)
# Split the data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.1, random_state=42)
X_train = np.expand_dims(X_train, axis=-1)
X_val = np.expand_dims(X_val, axis=-1)

# Define the function to optimize
def cnn_optimizer(filters, kernel_size, pool_size, dense_units, dropout_rate):
    model = Sequential()
    model.add(Conv1D(filters=int(filters), kernel_size=int(kernel_size), activation='relu', input_shape=(3, 1)))

    model.add(MaxPooling1D(pool_size=int(pool_size)))
    model.add(Flatten())
    model.add(Dense(units=int(dense_units), activation='relu'))
    model.add(Dense(160, activation='sigmoid'))

    model.compile(loss='mse', optimizer='adam', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=10, batch_size=16, validation_data=(X_val, y_val), verbose=0)

    # Evaluate the model on validation data
    y_pred = model.predict(X_val)
    y_pred_binary = np.round(y_pred)
    accuracy = acc(y_val, y_pred_binary)

    return accuracy

# Define the search space for hyperparameters
pbounds = {'filters': (4, 64),
           'kernel_size': (1, 3),
           'pool_size': (2, 3),
           'dense_units': (16, 128),
           'dropout_rate': (0.0, 0.5)}

# Perform Bayesian optimization
optimizer = BayesianOptimization(f=cnn_optimizer, pbounds=pbounds, random_state=42)
optimizer.maximize(init_points=5, n_iter=100)

# Get the best hyperparameters and accuracy
best_params = optimizer.max['params']
best_accuracy = optimizer.max['target']

print("Best Hyperparameters:", best_params)
print("Best Accuracy:", best_accuracy)

tt=time.time()-st
print("Total time taken for HPO: ",time.strftime("%H-%M-%S",time.gmtime(tt)))

# Define the hyperparameters obtained from Bayesian optimization
filters = int(best_params['filters'])  # Replace with the optimized value
kernel_size = int(best_params['kernel_size']) # Replace with the optimized value
pool_size = int(best_params['pool_size'])  # Replace with the optimized value
dense_units = int(round(best_params['dense_units'],0))  # Replace with the optimized value
dropout_rate = best_params['dropout_rate']  # Replace with the optimized value

# Build the 1D CNN model
model = Sequential()
model.add(Conv1D(filters=filters, kernel_size=kernel_size, activation='relu', input_shape=(3, 1)))
model.add(MaxPooling1D(pool_size=pool_size))
model.add(MaxPooling1D(pool_size=pool_size))
model.add(Flatten())
model.add(Dense(units=dense_units, activation='relu'))
model.add(Dense(160, activation='sigmoid'))

# Compile the model
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

pred=model.predict(X_val)
# print(y_val,pred[0])
p=binar_(pred)
print(np.shape(y_val[0]),np.shape(pred[0]))



y_tr=inv_tr(y_val)
pred=inv_tr(pred)
print(y_tr[0],pred[0])

r2(y_tr,pred)
nrmse(y_tr,pred)
# Print the model summary
model.summary()