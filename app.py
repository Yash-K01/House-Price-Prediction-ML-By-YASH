import streamlit as st
import pandas as pd
from sklearn.datasets import fetch_california_housing
import pickle
from sklearn.preprocessing import MinMaxScaler
import time
import numpy as np

st.title('Housing Price Prediction')

st.image('House.jpeg')

st.write('''This is a simple web application that predicts the price of a house based on various features such as the number of bedrooms, bathrooms, square footage, and location. The model used for prediction is trained on a dataset of housing prices and can provide an estimate of the price of a house based on the input features.''')

data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['MedHouseVal'] = data.target

X = df.iloc[:, :-2]
scaler = MinMaxScaler()
scaled_X = scaler.fit_transform(X)

st.sidebar.title('Select House Features🏠')
st.sidebar.image('https://www.svgrepo.com/show/382277/home-house-interface-ui-ux.svg')
all_value = []
for i in X.columns:
    value = st.sidebar.slider(f'Select{i} value')
    all_value.append(value)

final_data = all_value
final_data = scaler.transform([final_data])

with open('chatgpt_for_house.pkl', 'rb') as f:
    chatgpt = pickle.load(f)
print('Model Loaded Successfully...!')

price = chatgpt.predict(final_data)[0]

if price:
    with st.spinner('Wait for price Prediction...'):
        time.sleep(5)
    st.success(f'Predicted Price is :- ${np.abs(round(price*100000, 2))}')