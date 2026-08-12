# 📢 Ad Click-Through Rate (CTR) Prediction

A Machine Learning web application that predicts whether a user is likely to click on an advertisement based on user behavior and activity.

## 🚀 Project Overview

Click-Through Rate (CTR) prediction is commonly used in online advertising to estimate whether a user will interact with an advertisement.

This project uses a Machine Learning model to predict:

- 🖱️ Likely to Click
- ❌ Unlikely to Click

The application provides a simple web interface where users can enter information and receive a prediction along with the estimated click probability.

## ✨ Features

- Predicts advertisement click behavior
- Uses a Random Forest Machine Learning model
- Displays click probability
- Simple and user-friendly web interface
- Built with Python and Flask
- Beginner-friendly Machine Learning project

## 🧠 Machine Learning

The project uses a **Random Forest Classifier**.

### Input Features

The model uses the following information:

- User age
- Time spent on the website
- Number of pages viewed
- Previous advertisement clicks
- Device type

### Output

The model predicts:

```text
1 → Likely to Click
0 → Unlikely to Click


## Technologies Used
Python
Flask
Pandas
Scikit-learn
HTML
CSS
##Project Structure
ad-click-prediction/
│
├── model/
│   └── ctr_model.pkl
│
├── templates/
│   └── index.html
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
└── .gitignore