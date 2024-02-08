from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense
import time
import numpy as np
from ann_input import *
from sklearn.model_selection import train_test_split
from functions import *

st=time.time()
# Define your input and output data
X = np.loadtxt(params_p)
X[:,0]=[0.0073*p for p in X[:,0]]
X=np.log10(X)
y = np.loadtxt(dpk_p)

# Split the data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
X_train = np.expand_dims(X_train, axis=-1)
X_val = np.expand_dims(X_val, axis=-1)

# Define the hyperparameters obtained from Bayesian optimization
filters = 51  # Replace with the optimized value
kernel_size = 2  # Replace with the optimized value
pool_size = 2  # Replace with the optimized value
dense_units = 68  # Replace with the optimized value
dropout_rate = 0.4753571532049581,  # Replace with the optimized value

# Build the 1D CNN model
model = Sequential()
model.add(Conv1D(filters=filters, kernel_size=kernel_size, activation='relu', input_shape=(3, 1)))
model.add(MaxPooling1D(pool_size=pool_size))
model.add(Flatten())
model.add(Dense(units=dense_units, activation='relu'))
model.add(Dense(160, activation='sigmoid'))

# Compile the model
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

pred=model.predict(X_val)
print(y_val,pred[0])
pred=inv_tr(pred)
y_val=inv_tr(y_val)
print(y_val[0],pred[0])
r2(y_val,pred)
nrmse(y_val,pred)
# Print the model summary
model.summary()
tt=time.time()-st
print("Total time taken: ",time.strftime("%H-%M-%S",time.gmtime(tt)))