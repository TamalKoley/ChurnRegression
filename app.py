import numpy as np;
import pandas as pd;
import streamlit as st;
import tensorflow as tf;
from sklearn.preprocessing import OneHotEncoder,LabelEncoder,StandardScaler;
import pickle;

with open('le_enc_gender.pkl','rb') as file:
    le_gen=pickle.load(file);

with open('ohe_geo.pkl','rb') as file:
    ohe_geo=pickle.load(file);

with open('scalar.pkl','rb') as file:
    scalar=pickle.load(file)

model=tf.keras.models.load_model('model.h5');

st.title('Churn Analysis Regression');

credit_score=st.number_input('Credit Score');
geography=st.selectbox('Geography',ohe_geo.categories_[0]);
gender=st.selectbox('Gender',le_gen.classes_);
age=st.slider('Age',18,100);
tenure=st.slider('Tenure',0,10);
balance=st.number_input('Balance');
no_of_product=st.number_input('Number Of Product');
is_cr_card=st.selectbox('Has Credit Card ?',[0,1]);
is_actv_member=st.selectbox('Is Active Member ?',[0,1]);
is_exited=st.selectbox('Has Exited ?',[0,1]);

input_data={
    'CreditScore' : credit_score,
    'Geography' : geography,
    'Gender' : gender,
    'Age' : age,
    'Tenure' : tenure,
    'Balance' : balance,
    'NumOfProducts' : no_of_product,
    'HasCrCard' : is_cr_card,
    'IsActiveMember' : is_actv_member,
    'Exited' : is_exited
};

input_df=pd.DataFrame([input_data]);
input_df['Gender']=le_gen.transform(input_df['Gender']);
geo_encoded=ohe_geo.transform([input_df['Geography']]).toarray();
geo_encoded_df=pd.DataFrame(geo_encoded,columns=ohe_geo.get_feature_names_out(['Geography']));
input_df=pd.concat([input_df.drop(columns=['Geography']),geo_encoded_df],axis=1);
input_df=scalar.transform(input_df);
estimatedSalary=model.predict(input_df);

st.write('The Estimated salary is ',estimatedSalary[0][0]);



