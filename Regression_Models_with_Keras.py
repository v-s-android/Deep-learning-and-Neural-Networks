"""
Introduction
As we discussed in the videos, despite the popularity of more powerful libraries such as PyToch and TensorFlow, they are not easy to use and have a steep learning curve.
So, for people who are just starting to learn deep learning, there is no better library to use other than the Keras library.

Keras is a high-level API for building deep learning models. It has gained favor for its ease of use and syntactic simplicity facilitating fast development.
As you will see in this lab and the other labs in this course, building a very complex deep learning network can be achieved with Keras with only few lines of code. 
You will appreciate Keras even more, once you learn how to build deep models using PyTorch and TensorFlow in the other courses.

So, in this lab, you will learn how to use the Keras library to build a regression model.

Objectives for this Notebook
How to use the Keras library to build a regression model
Download and clean the data set
Build a neural network
Train and test the network
"""

!pip install numpy==2.0.2
!pip install pandas==2.2.2
!pip install tensorflow_cpu==2.18.0

"""
To use Keras, you will also need to install a backend framework – such as TensorFlow.
If you install TensorFlow 2.16 or above, it will install Keras by default.

We are using the CPU version of tensorflow since we are dealing with smaller datasets. You may install the GPU version of tensorflow on your machine to accelarate 
the processing of larger datasets

Suppress the tensorflow warning messages
We use the following code to suppress the warning messages due to use of CPU architechture for tensoflow.

You may want to comment out these lines if you are using the GPU architechture
"""

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import pandas as pd
import numpy as np
import keras

import warnings
warnings.simplefilter('ignore', FutureWarning)

"""
We will be playing around with the same dataset that we used in the videos.

The dataset is about the compressive strength of different samples of concrete based on the volumes of the different ingredients that were used to make them.
Ingredients include:

Cement
Blast furnace slag
Fly ash
Water
Superplasticizer
Coarse aggregate
Fine aggregate
"""

# Download and Clean the Data Set

filepath='https://s3-api.us-geo.objectstorage.softlayer.net/cf-courses-data/CognitiveClass/DL0101EN/labs/data/concrete_data.csv'
concrete_data = pd.read_csv(filepath)

concrete_data.head()

# Let's check how many data points we have
concrete_data.shape() # (1030, 9) So, there are approximately 1000 samples to train our model on. Because of the few samples, we have to be careful not to overfit the training data.

# Let's check the dataset for any missing values.
concrete_data.describe()

concrete_data.isnull().sum()
"""
Cement                0
Blast Furnace Slag    0
Fly Ash               0
Water                 0
Superplasticizer      0
Coarse Aggregate      0
Fine Aggregate        0
Age                   0
Strength              0
dtype: int64

The data looks very clean and is ready to be used to build our model.
"""

"""
Split data into predictors and target
The target variable in this problem is the concrete sample strength. Therefore, our predictors will be all the other columns.
"""

target = concrete_data['Strength'] # Strength column
predictors = concrete_data.drop(columns = ['Strength']) # all columns except Strength

"""
Let's do a quick sanity check of the predictors and the target dataframes.
"""
predictors.head()

target.head()
"""
0    79.99
1    61.89
2    40.27
3    41.05
4    44.30
Name: Strength, dtype: float64
"""

# Finally, the last step is to normalize the data by substracting the mean and dividing by the standard deviation.
predictor_norm = ( predictors - predictors.mean())/ predictors.std()
predictor_norm.head()

# Let's save the number of predictors to n_cols since we will need this number when building our network.
n_cols = predictors_norm.shape[1] # number of predictors predictors.shape -> (1030, 8)
print(n_cols) # 8

"""
Import Keras Packages
Let's import the rest of the packages from the Keras library that we will need to build our regression model.
"""
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import Input

"""
Build a Neural Network
Let's define a function that defines our regression model for us so that we can conveniently call it to create our model.
"""

def regression_model():
    # create model
    model = Sequential()
    model.add(Input(shape=(n_cols,)))
    model.add(Dense(50, activation='relu'))
    model.add(Dense(50, activation='relu')) # function create a model that has two hidden layers, each of 50 hidden units.
    model.add(Dense(1))
    
    # compile model
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

"""
Train and Test the Network¶
Let's call the function now to create our model.
"""

model = regression_model()

# Next, we will train and test the model at the same time using the fit method. We will leave out 30% of the data for validation and we will train the model for 100 epochs.

model.fit(predictor_norm , target , validation_split=0.3, epochs= 100, verbose=2)
"""
Epoch 1/100
23/23 - 1s - 50ms/step - loss: 1639.2434 - val_loss: 1140.8203
Epoch 2/100
23/23 - 0s - 8ms/step - loss: 1499.6906 - val_loss: 1009.2705
Epoch 3/100
23/23 - 0s - 8ms/step - loss: 1271.0037 - val_loss: 805.8727
Epoch 4/100
23/23 - 0s - 7ms/step - loss: 939.7241 - val_loss: 557.6386
Epoch 5/100
...
23/23 - 0s - 7ms/step - loss: 31.8661 - val_loss: 133.0296
Epoch 99/100
23/23 - 0s - 7ms/step - loss: 31.5238 - val_loss: 133.5639
Epoch 100/100
23/23 - 0s - 7ms/step - loss: 31.1847 - val_loss: 134.3162
<keras.src.callbacks.history.History at 0x7de9a4a2f140>

Feel free to vary the following and note what impact each change has on the model's performance:

1. Increase or decreate number of neurons in hidden layers
2. Add more hidden layers
3. Increase number of epochs
"""


"""
Practice Exercise 1
Now using the same dateset,try to recreate regression model featuring five hidden layers, each with 50 nodes and ReLU activation functions, a single output layer, 
optimized using the Adam optimizer.
"""

def regression_model_5():
    #n_cols = predictors_norm.shape[1] # Number of input features
    model = Sequential()
    model.add(Input(shape= (n_cols,)))  # Set the number of input features
    model.add(Dense(50, activation='relu'))
    model.add(Dense(50, activation='relu'))
    model.add(Dense(50, activation='relu'))
    model.add(Dense(50, activation='relu'))
    model.add(Dense(50, activation='relu'))
    model.add(Dense(1))

    model.compile(optimizer='adam',loss= 'mean_squared_error')
    return model

"""
Practice Exercise 2
Train and evaluate the model simultaneously using the fit() method by reserving 10% of the data for validation and training the model for 100 epochs
"""
model_5 = regression_model_5()
model_5.fit(predictors_norm, target, validation_split= 0.1, epochs=100, verbose = 2)

"""
Epoch 1/100
29/29 - 3s - 91ms/step - loss: 1460.6953 - val_loss: 794.4659
Epoch 2/100
29/29 - 0s - 8ms/step - loss: 507.1359 - val_loss: 277.8204
Epoch 3/100
29/29 - 0s - 8ms/step - loss: 226.8122 - val_loss: 250.9681
Epoch 4/100
29/29 - 0s - 7ms/step - loss: 196.0933 - val_loss: 215.2538
Epoch 5/100
29/29 - 0s - 7ms/step - loss: 177.9884 - val_loss: 191.8159
...
Epoch 98/100
29/29 - 0s - 7ms/step - loss: 12.3954 - val_loss: 32.6411
Epoch 99/100
29/29 - 0s - 7ms/step - loss: 12.5027 - val_loss: 34.6425
Epoch 100/100
29/29 - 0s - 7ms/step - loss: 12.3668 - val_loss: 34.2334
<keras.src.callbacks.history.History at 0x7de978a32630>
"""

"""
Based on the results, we notice that:

Adding more hidden layers to the model increases its capacity to learn and represent complex relationships within the data. This allows the model to better identify, as a result,
the model becomes more effective at fitting the training data and potentially improving its predictions.
By reducing the proportion of data set aside for validation and using a larger portion for training, the model has access to more examples to learn from. This additional 
training data helps the model improve its understanding of the underlying trends, which can lead to better overall performance.
"""

