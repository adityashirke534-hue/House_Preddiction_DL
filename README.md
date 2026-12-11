# House_Preddiction_DP
# 🏙️ Mumbai Estates – AI Property Valuation

An AI-powered property price prediction web application that estimates residential property prices across Mumbai using an Artificial Neural Network (ANN) built with PyTorch.

## 🚀 Project Overview

Mumbai Estates is a machine learning and deep learning project designed to estimate property prices based on important property characteristics such as:

- Location
- Property area (sqft)
- BHK configuration
- Number of bathrooms and balconies
- Floor and total building floors
- Property age
- Furnishing status
- Property type
- Building type
- Parking availability
- Distance to railway station
- Amenities score

Users can enter property details through an interactive Streamlit interface and receive an estimated property value in Indian Rupees.

## ✨ Features

- AI-based property price prediction.
- Artificial Neural Network (ANN) regression model.
- Mumbai locality selection organized by railway zones.
- StandardScaler-based feature preprocessing.
- Interactive and responsive Streamlit interface.
- Property summary and estimated valuation in ₹ Lakhs and ₹ Crores.

## 🧠 Model Architecture

The project uses a feed-forward Artificial Neural Network built using PyTorch.

**ANN Architecture:**

```text
Input Layer:       63 Features
       |
Hidden Layer 1:    64 Neurons
       |
ReLU Activation
       |
Hidden Layer 2:    32 Neurons
       |
ReLU Activation
       |
Hidden Layer 3:    16 Neurons
       |
ReLU Activation
       |
Output Layer:       1 Neuron
       |
Predicted Property Price
```

**Preprocessing:**
- StandardScaler for input feature normalization.
- One-hot encoding for categorical features.
- Original target variable (`price_lakh`) kept unscaled.

## 📊 Model Performance

The ANN achieved the following results during evaluation:

| Evaluation Metric | ANN Result |
|---|---:|
| R² Score | 0.9389 |
| MAE | ₹32.53 Lakhs |
| RMSE | ₹47.84 Lakhs |

These metrics represent performance on the project's synthetic dataset and should not be interpreted as real-world market accuracy.

## 🛠️ Tech Stack

- **Programming Language:** Python
- **Deep Learning:** PyTorch
- **
