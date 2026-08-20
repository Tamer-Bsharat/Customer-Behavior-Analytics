# Retail Purchase Prediction Project

** Overview
This project provides an advanced analysis of retail customer transaction data. The primary objective is to predict customer subscription status and segment customers using various Machine Learning and Deep Learning techniques. 

The project utilizes a dataset of 3,900 records, focusing on data cleaning, handling class imbalance, and building high-performance predictive models.

** 🚀 Key Features
- **Data Preprocessing:** Implementation of data cleaning, categorical data encoding, and Z-score standardization.
- **Handling Imbalance:** Utilization of up-sampling techniques to ensure robust model training.
- **Clustering:** Application of K-Means (K=4) to uncover latent customer behavior patterns.
- **Modeling:** Evaluation and comparison of six classification models:
    - Logistic Regression
    - Decision Tree
    - Random Forest
    - K-Nearest Neighbors (KNN)
    - Support Vector Machine (SVM)
    - Multilayer Perceptron (MLP) Neural Network

** 📊 Performance Summary
The models demonstrated significant predictive power:
- **Neural Network (MLP):** Achieved the highest discriminative power with an AUC-ROC of **0.9190**.
- **Logistic Regression:** Achieved high accuracy with a score of **86.41%**.

** 📁 Repository Structure
```text
├── data/              # Dataset files
├── notebooks/         # Jupyter Notebooks for analysis
├── outputs/           # Generated charts and model results
├── src/               # Source code
├── requirements.txt   # Required Python libraries
└── README.md          # Project documentation
