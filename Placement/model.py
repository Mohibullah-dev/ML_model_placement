import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from mlxtend.plotting import plot_decision_regions

df = pd.read_csv('/home/kali/programing/detaset/placement.csv',usecols=['cgpa','iq','placement'])
x = df.iloc[:,0:2]
y = df.iloc[:,-1].values
x_train,x_test,y_train,y_test=train_test_split(
    x,y,
    test_size=0.1
)
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
clf = LogisticRegression()
clf.fit(x_train,y_train)
y_pred = clf.predict(x_test)
acc_scr = accuracy_score(y_test,y_pred)
plt.figure(figsize=(20,15))
plot_decision_regions(x_train,y_train,clf=clf,legend = 2)
with open('model.pkl', 'wb') as f:
    pickle.dump((clf, scaler), f) 
print(acc_scr)
plt.show()