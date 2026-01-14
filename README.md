=> Project Description

This project is a Spam Email Classifier built using Machine Learning and Natural Language Processing (NLP) techniques.
It classifies email or message text as SPAM or NOT SPAM (Ham) using the Naive Bayes algorithm.

The model is trained on a labeled dataset of SMS/email messages and uses TF-IDF vectorization to convert text data into numerical features suitable for machine learning.

=> Features

Text preprocessing using TF-IDF Vectorizer

Binary classification (Spam / Not Spam)

Uses Multinomial Naive Bayes

Model evaluation with accuracy score and classification report

Custom function to predict new messages

=> Technologies Used

Python

Pandas

Scikit-learn

NLP (TF-IDF)

=> Dataset

Dataset file: spam.csv

Encoding: latin-1

Columns used:

v1 → Label (ham or spam)

v2 → Message text

=> How It Works

Load and clean the dataset

Encode labels (ham = 0, spam = 1)

Split data into training and testing sets

Convert text into numerical features using TF-IDF

Train a Multinomial Naive Bayes classifier

Evaluate model performance

Predict whether a new message is spam or not

▶️ How to Run the Project
1️⃣ Install Required Libraries
pip install pandas scikit-learn
2️⃣ Run the Python Script
python main.py