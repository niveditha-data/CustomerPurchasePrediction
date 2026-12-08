\# Customer Purchase Prediction System



A Machine Learning web application that predicts whether an online shopper is likely to make a purchase based on their browsing behaviour.



\## Project Overview



This project uses a Random Forest Classifier to predict customer purchase intentions using the Online Shoppers Purchasing Intention Dataset.



The application provides an interactive interface built with Streamlit, allowing users to enter visitor details and receive purchase predictions.



\## Technologies Used



\- Python

\- Pandas

\- Scikit-learn

\- Streamlit

\- Joblib

\- Machine Learning



\## Machine Learning Model



\- Algorithm: Random Forest Classifier

\- Dataset: Online Shoppers Purchasing Intention Dataset

\- Dataset Size: 12,330 records

\- Test Accuracy: 89.9%



Note: Accuracy alone does not describe the model's performance on purchase predictions. The model achieved approximately 51% recall for the purchase class on the test set.



\## Features



\- Interactive Streamlit dashboard

\- Customer browsing behaviour inputs

\- Purchase probability prediction

\- Likely or unlikely purchase classification

\- Random Forest machine learning model



\## How to Run



1\. Clone this repository.

2\. Install the required packages:



&#x20;  pip install -r requirements.txt



3\. Run the application:



&#x20;  streamlit run app.py



\## Dataset



Online Shoppers Purchasing Intention Dataset from the UCI Machine Learning Repository.



https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset



\## Project Structure



\- app.py - Streamlit web application

\- train\_model.py - Model training script

\- customer\_purchase\_model.pkl - Trained model

\- feature\_names.pkl - Model feature names

\- online\_shoppers\_intention.csv - Dataset

\- requirements.txt - Required Python packages

\- .gitignore - Files excluded from Git



\## Author



Niveditha C.

