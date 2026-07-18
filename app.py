#import libraries
#A Python framework used to build interactive web applications
import streamlit as st 
#used for data manipulation,analysis and cleaning
import pandas as pd   
#used for saving and loading trained machine learning models and preprocessing objects
import joblib

#Loading saved model
model=joblib.load("./LR_model.pkl")
scaler=joblib.load("./scaler.pkl")
encoded_columns=joblib.load("./columns.pkl")

#Displaying title and Description
# Configure the Streamlit page
# page_title sets the title shown in the browser tab.
# layout="centered" keeps the app centered on the screen for a clean and user-friendly interface.
st.set_page_config( page_title="Ford Car Price Predictor",layout="centered")

st.title("Ford Car Price Predictor")
st.write("Enter the car details below to predict its selling price.")

#Taking numerical inputs
year=st.number_input(
    "Manufacturing year",
    min_value=2000,
    max_value=2026,
    value=2020
)

mileage=st.number_input(
    "Mileage",
    min_value=20,
    max_value=100000,
    value=10000
)

tax=st.number_input(
    "Tax",
    min_value=0,
    max_value=300,
    value=150
)

mpg=st.number_input(
    "MPG",
    min_value=10,
    max_value=80,
    value=40
)

engineSize=st.number_input(
    "EngineSize",
    min_value=1,
    max_value=5,
    value=2
)

#Dropdown selection
transmission=st.selectbox(
    "Transmission",
    [
        "Automatic",
        "Manual",
        "Semi-Auto"
    ]
)

fuelType=st.selectbox(
    "fuelType",
    [
        "Petrol",
        "Diesel"
    ]
)

#Text input
model_name=st.text_input("Model","Focus")

#predict button
if st.button("Predict Price"):

 #creating input dataframe
 input_df=pd.DataFrame({
  "year":[year],
  "model":[model_name],
  "transmission":[transmission],
  "mileage":[mileage],
  "fuelType":[fuelType],
  "tax":[tax],
  "mpg":[mpg],
  "engineSize":[engineSize]
 })

 #One-Hot Encoding
 input_df=pd.get_dummies(input_df).astype(int)
 input_df=input_df.reindex(columns=encoded_columns,fill_value=0)

 #scaling
 numeric_col=["year","mileage","tax","mpg","engineSize"]
 input_df[numeric_col]=scaler.transform(input_df[numeric_col])
 print(input_df)

 prediction=model.predict(input_df)
 st.success(f"Estimated Price: £{prediction[0]:,.2f}")

 

