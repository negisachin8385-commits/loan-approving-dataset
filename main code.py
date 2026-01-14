import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import  f1_score
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB

df=pd.read_csv("loan_data.csv")
print(df)

# first five rows
print('-------------first five rows--------------')
print(df.head())

# last five rows
print('--------------last five rows----------------')
print(df.tail())

# info
print('---------------info-------------------')
print(df.info())

# describe
print('---------------describe-------------')
print(df.describe())

# check shape
print('--------------check shape----------')
print(df.shape)

# check missing values
print('--------------check missing values-----------')
print(df.isnull().sum())

# check duplicate values
print(df.duplicated().sum())

# remove irrelevant data
df=df.drop(["person_gender"],axis=1)
print(df)

# handle categorical values
le=LabelEncoder()
df["person_education"]=le.fit_transform(df['person_education'])
df["person_home_ownership"]=le.fit_transform(df["person_home_ownership"])
df["loan_intent"]=le.fit_transform(df["loan_intent"])
df["previous_loan_defaults_on_file"]=le.fit_transform(df["previous_loan_defaults_on_file"])
print(df)

# split data into target variabel and features
print('-----------split data into target variabel and features-----------')
x=df.drop("loan_status",axis=1)
print(x)

y=df["loan_status"]
print(y)

# normalization
print('-----------------normalization--------------')
minmax=MinMaxScaler()
x_minmax=minmax.fit_transform(x)
print(x_minmax)

# check imbalance data
print('-------------check imbalance data------------')
count_class=y.value_counts()
print("-----------each class's count-----------\n",count_class)
plt.bar(count_class.index,count_class.values)
plt.xlabel("class")
plt.ylabel("counts")
plt.title("loan approving")
plt.show()

# smote techinques
print('--------------smote techniques----------')
smote=SMOTE(sampling_strategy="minority", random_state=42)
x_minmax,y=smote.fit_resample(x_minmax,y)
y.value_counts()

# recheck imbalance data
print('-----------------recheck imbalance data------------')
count_class_sm=y.value_counts()
print("-----------each class's count-----------\n",count_class_sm)
plt.bar(count_class_sm.index,count_class_sm.values)
plt.xlabel("class")
plt.ylabel("counts")
plt.title("loan approving")
plt.show()

# split data into training and testing
print('------------split data into training and testing------------')
x_train,x_test,y_train,y_test=train_test_split(x_minmax,y,train_size=0.8,test_size=0.2,random_state=42,shuffle=True)

print("x_train",x_train)
print('x_train.shape',x_train.shape)
print('y_train.shape',y_train.shape)
print('x_test.shape',x_test.shape)
print('y_test.shape',y_test.shape)

# model training 1
print('--------------model training 1---------------')
model=LogisticRegression()
model.fit(x_train,y_train)

y_predict=model.predict(x_test)

# model testing 1
print('------------model testing 1 logistic regression--------------------')
accuracy_lg=accuracy_score(y_test,y_predict)
print(accuracy_lg*100)

precision_lg=precision_score(y_test,y_predict)
print(precision_lg*100)

recall_lg=recall_score(y_test,y_predict)
print(recall_lg*100)

f1_lg=f1_score(y_test,y_predict)
print(f1_lg*100)

confusion_lg=confusion_matrix(y_test,y_predict)
print(confusion_lg*100)

# model training 2
print('------------model training 2-------------')
tree=DecisionTreeClassifier(random_state=42)
tree.fit(x_train,y_train)

y_predict=tree.predict(x_test)

# model testing 2
print('------------model testing 2 decision tree--------------------')
accuracy_tree=accuracy_score(y_test,y_predict)
print(accuracy_tree*100)

precision_tree=precision_score(y_test,y_predict)
print(precision_tree*100)

recall_tree=recall_score(y_test,y_predict)
print(recall_tree*100)

f1_tree=f1_score(y_test,y_predict)
print(f1_tree*100)

confusion_tree=confusion_matrix(y_test,y_predict)
print(confusion_tree*100)

# model training 3
print('-------------model training 3---------------')
forest=RandomForestClassifier(n_estimators=100, random_state=42)
forest.fit(x_train,y_train)

y_predict=forest.predict(x_test)

# model testing 3
print('------------model testing 3 random forest--------------------')
accuracy_forest=accuracy_score(y_test,y_predict)
print(accuracy_forest*100)

precision_forest=precision_score(y_test,y_predict)
print(precision_forest*100)

recall_forest=recall_score(y_test,y_predict)
print(recall_forest*100)

f1_forest=f1_score(y_test,y_predict)
print(f1_forest*100)

confusion_forest=confusion_matrix(y_test,y_predict)
print(confusion_forest*100)

# model training 4
k_near=KNeighborsClassifier(n_neighbors=5)
k_near.fit(x_train,y_train)
y_predict=k_near.predict(x_test)

# model testing 4
print('------------model testing 4 k neighbours--------------------')
accuracy_k_near=accuracy_score(y_test,y_predict)
print(accuracy_k_near*100)

precision_k_near=precision_score(y_test,y_predict)
print(precision_k_near*100)

recall_k_near=recall_score(y_test,y_predict)
print(recall_k_near*100)

f1_k_near=f1_score(y_test,y_predict)
print(f1_k_near*100)

confusion_k_near=confusion_matrix(y_test,y_predict)
print(confusion_k_near*100)

# model training 5
multi=MultinomialNB()
multi.fit(x_train,y_train)
 
y_predict=multi.predict(x_test)

# model testing 5
print('------------model testing 5 navies bayes-------------------')
accuracy_multi=accuracy_score(y_test,y_predict)
print(accuracy_multi*100)

precision_multi=precision_score(y_test,y_predict)
print(precision_multi*100)

recall_multi=recall_score(y_test,y_predict)
print(recall_multi*100)

f1_multi=f1_score(y_test,y_predict)
print(f1_multi*100)

confusion_multi=confusion_matrix(y_test,y_predict)
print(confusion_multi*100)

# graph 
x=["Logistic Regression", "Decision Tree","Random Forest","K Neighbours","Navie Bayes"]
y=[accuracy_lg*100, accuracy_tree*100,accuracy_forest*100,accuracy_k_near*100,accuracy_multi*100]
c=["red","lightgreen", "lightseagreen","violet","yellow"]
plt.bar(x,y,width=0.3,color=c)
plt.title("Loan Apporving")
plt.xlabel("----------Algorithum----------")
plt.ylabel("---------Accuracy----------")
plt.show()