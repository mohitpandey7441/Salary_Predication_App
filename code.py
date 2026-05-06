import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

 # Load the dataset
dataset = pd.read_csv(r'C:\AVSCODE\ML_Folder\Salary_Analysis\Salary_Data.csv')

# Check the shape of the dataset
print("Dataset Shape:", dataset.shape)  # (30, 2)

# Feature selection (independent variable X and dependent variable y)
x = dataset.iloc[:,:-1]  # Years of experience (Independent variable)
y = dataset.iloc[:, -1] # Salary (Dependent variable)

# Split the dataset into training and testing sets (80% training, 20% testing)
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=0)



# You don't need to reshape y_train, as it's the target variable
# Fit the Linear Regression model to the training set
from sklearn.linear_model import LinearRegression
regressor = LinearRegression()
regressor.fit(x_train, y_train) 

# Predicting the results for the test set
y_pred = regressor.predict(x_test)

comparision = pd.DataFrame({'Actual': y_test, 'Prediction': y_pred})
print(comparision) 


# Visualizing the Training set results
plt.scatter(x_test, y_test, color = 'Red') # Real salary data (training)
plt.plot(x_train, regressor.predict(x_train), color = 'blue') # Predicted 
plt.title('Salary of employee based on experience')
plt.xlabel('Experience')
plt.ylabel('Salary')
plt.show()





# validataion or future data
model_coef = regressor.coef_
print(model_coef) 

model_const = regressor.intercept_
print(model_const)

y_12 = model_coef * 12 + model_const
print(y_12)

y_20 = model_coef * 20 + model_const
print(y_20)



# Median

dataset.mean()
dataset['Salary'].mean()

# Median
dataset.median()
dataset['Salary'].median()

# Mode

dataset.mode()
dataset['Salary'].mode()

# Varience

dataset.var()

dataset['Salary'].var()

# std
dataset.std()

# Cofficent of variation

from scipy.stats import variation
variation(dataset.values)
variation(dataset['Salary'])

# Correlation

dataset.corr()

dataset['Salary'].corr(dataset['YearsExperience'])

#sknesss
dataset.skew()
dataset['Salary'].skew()

# std error

dataset.sem()
dataset['Salary'].sem()

# Z-score

import scipy.stats as stats
dataset.apply(stats.zscore)
stats.zscore(dataset['Salary'])

# ssr

y_mean = np.mean(y)
SSR = np.sum((y_pred-y_mean)**2)
print(SSR)

# SSe
y = y[0:6]
SSE = np.sum((y-y_pred)**2)
print(SSE)

# SSt
mean_total = np.mean(dataset.values)
SST = np.sum((dataset.values-mean_total)**2)
print(SST)

# r2
r_square = 1-SSR/SST
print(r_square)

# bias
bias = regressor.score(x_train, y_train)
print(bias)

# variance

variance = regressor.score(x_test , y_test)
print(variance)


# Import pickle
import pickle

# Save the treained model as pickle 
filename = 'linear_regression_model.pkl'

# open a file as a binary
with open(filename, 'wb')as file:
   pickle.dump(regressor, file)
   
print("Model has been pickled and saved as linear_regression_model.pkl")

import os
os.getcwd()


