import streamlit as st
import numpy as np
import pickle 

model = pickle.load(open(r'C:\AVSCODE\spyder\linear_regression_model.pkl','rb'))


# SEt Title
st.title("Salary Predication App")

# Add a brief description
st.write("This app predicts the salary based on years of expreience using a linear regression model")

# Add input widgets 

years_experince = st.number_input("Enter years of Experince: ", min_value =0.0,
                                  max_value=50.0, value=1.0, step=0.5)

# When the buttion is clicked 
if st.button("Predict Salary"):
  # make a prediction using the trained model
  experience_input =  np.array([[years_experince]])
  predication = model.predict(experience_input)
  
  
  # Display the result
  st.success(f"The predicated salary for {years_experince} years of experience is:${predication[0]:,.2f}")
  
st.write("The model was trained using a dataset of salaries and years of experience ")  
