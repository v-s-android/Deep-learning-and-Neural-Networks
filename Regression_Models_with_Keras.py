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

