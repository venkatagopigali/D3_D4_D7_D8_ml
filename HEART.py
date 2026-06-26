import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,accuracy_score
st.title("HEART DISEASE PREDICTION")
data=pd.read_csv("siva.csv")
print(data.columns)
X=data[['Age', 'Cholesterol', 'Max_heart_rate', 'Blood_pressure','Old_peak']]
y=data['Heart_Disease']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25)
model=LogisticRegression()
model.fit(X_train,y_train)
age=st.number_input("Enter your age    :")
ch=st.number_input("Enter your cholestral   :")
mh=st.number_input("Enter your Max heart rate   :")
bp=st.number_input("Enter your Bp   :")
op=st.number_input("Enter your old peak  :")
bt=st.button("Submit")
if bt:
    output=model.predict([[age,ch,mh,bp,op]])
    if output==0:
        st.write("No")
    else:
        st.write("Yes")

train_pred=model.predict(X_train)
test_pred=model.predict(X_test)

report_train=accuracy_score(y_train,train_pred)
report_test=accuracy_score(y_test,test_pred)

st.write(report_train)
st.write(report_test)



