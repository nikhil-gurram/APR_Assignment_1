# APR Assignment 1: Iris Dataset Classification using Logistic Regression

**Student:** Gurram Nikhil
**Course:** Advanced Pattern Recognition (APR)
**Date:** September 19, 2025
**Assignment:** Assignment 1 - Machine Learning Algorithm Implementation

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset Information](#dataset-information)
3. [Algorithm Implementation](#algorithm-implementation)
4. [Project Structure](#project-structure)
5. [Installation and Setup](#installation-and-setup)
6. [How to Run](#how-to-run)
7. [Results and Performance](#results-and-performance)
8. [Key Findings](#key-findings)
9. [Screenshots](#screenshots)
10. [GitHub Repository](#github-repository)
11. [References](#references)

## 🎯 Project Overview

This project demonstrates the implementation of **Logistic Regression** algorithm on the famous **Iris Dataset** for multi-class classification. The goal is to predict the species of iris flowers based on their physical measurements.

### Objectives

- Implement logistic regression from scratch using Python and scikit-learn
- Perform comprehensive exploratory data analysis (EDA)
- Evaluate model performance using various metrics
- Visualize results and model insights
- Create a complete machine learning pipeline

## 🌸 Dataset Information

### The Iris Dataset

The Iris dataset is a classic dataset in machine learning and statistics, introduced by Ronald Fisher in 1936.

- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/iris)
- **Size:** 150 samples
- **Features:** 4 numerical features
- **Classes:** 3 species (balanced dataset with 50 samples each)

### Features

1. **Sepal Length** (cm) - Length of the sepal
2. **Sepal Width** (cm) - Width of the sepal
3. **Petal Length** (cm) - Length of the petal
4. **Petal Width** (cm) - Width of the petal

### Target Classes

1. **Iris Setosa** - Small flowers with distinctive characteristics
2. **Iris Versicolor** - Medium-sized flowers
3. **Iris Virginica** - Larger flowers

## 🤖 Algorithm Implementation

### Logistic Regression

Logistic regression is a statistical method used for binary and multi-class classification problems. It uses the logistic function to model the probability of class membership.

#### Key Features of Our Implementation:

- **Multi-class Strategy:** One-vs-Rest (OvR)
- **Solver:** liblinear (suitable for small datasets)
- **Regularization:** L2 (Ridge) regularization
- **Feature Scaling:** StandardScaler for optimal performance

#### Mathematical Foundation:

The logistic function (sigmoid):

```
σ(z) = 1 / (1 + e^(-z))
```

Where z = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ

For multi-class classification, we use the One-vs-Rest approach, training separate binary classifiers for each class.

## 📁 Project Structure

```
APR_Assignment_1/
├── iris_analysis.ipynb          # Main Jupyter notebook with complete analysis
├── iris_logistic_regression.py  # Standalone Python script
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── data/                        # Directory for datasets (if using local files)
├── images/                      # Generated plots and visualizations
│   ├── iris_data_visualization.png
│   ├── iris_model_results.png
│   └── iris_coefficients.png
└── report/                      # Assignment report and documentation
    └── APR_Assignment_1_Report.pdf
```

## 🔧 Installation and Setup

### Prerequisites

- Python 3.7 or higher
- pip package manager
- Jupyter Notebook (optional, for running .ipynb file)

### Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

Or install all dependencies at once:

```bash
pip install -r requirements.txt
```

### requirements.txt

```
numpy>=1.19.0
pandas>=1.1.0
matplotlib>=3.3.0
seaborn>=0.11.0
scikit-learn>=0.24.0
jupyter>=1.0.0
```

## 🚀 How to Run

### Option 1: Using Jupyter Notebook (Recommended)

1. Open terminal/command prompt
2. Navigate to the project directory:
   ```bash
   cd APR_Assignment_1
   ```
3. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
4. Open `iris_analysis.ipynb` in the Jupyter interface
5. Run all cells sequentially (Cell → Run All)

### Option 2: Using Python Script

1. Navigate to the project directory:
   ```bash
   cd APR_Assignment_1
   ```
2. Run the Python script:
   ```bash
   python iris_logistic_regression.py
   ```

### Expected Runtime

- Complete analysis: 2-3 minutes
- Generates 3 visualization files
- Displays comprehensive results in console/notebook

## 📊 Results and Performance

### Model Performance Metrics

- **Training Accuracy:** ~97-100%
- **Test Accuracy:** ~95-100%
- **Cross-validation Score:** ~96-98%

### Detailed Results

| Species    | Precision | Recall    | F1-Score  | Support |
| ---------- | --------- | --------- | --------- | ------- |
| Setosa     | 1.00      | 1.00      | 1.00      | 15      |
| Versicolor | 0.93-1.00 | 0.93-1.00 | 0.93-1.00 | 15      |
| Virginica  | 0.93-1.00 | 0.93-1.00 | 0.93-1.00 | 15      |

### Confusion Matrix

The model typically achieves perfect or near-perfect classification with minimal misclassifications between Versicolor and Virginica species.

## 🔍 Key Findings

### 1. Data Insights

- **Perfect Linear Separability:** Iris Setosa is completely separable from other species
- **Feature Importance:** Petal measurements (length and width) are more discriminative than sepal measurements
- **High Correlation:** Strong positive correlation between petal length and petal width

### 2. Model Performance

- **Excellent Accuracy:** Logistic regression achieves >95% accuracy on test data
- **Low Overfitting:** Minimal gap between training and test performance
- **Robust Generalization:** Model performs well on unseen data

### 3. Feature Analysis

- **Most Important Feature:** Petal length shows highest discriminative power
- **Least Important Feature:** Sepal width has lower importance for classification
- **Feature Scaling Impact:** Standardization improves model convergence and performance

## 📚 GitHub Repository

### Repository Setup Instructions

1. **Create a new repository on GitHub:**

   - Go to [GitHub](https://github.com)
   - Click "New Repository"
   - Name: `APR-Assignment-1-Iris-Classification`
   - Description: "Iris dataset classification using logistic regression for APR course"
   - Set to Public
   - Initialize with README

2. **Clone and upload your project:**

   ```bash
   git clone https://github.com/yourusername/APR-Assignment-1-Iris-Classification.git
   cd APR-Assignment-1-Iris-Classification

   # Copy your project files here
   git add .
   git commit -m "Initial commit: Iris classification using logistic regression"
   git push origin main
   ```

3. **Recommended Repository Structure:**

   ```
   APR-Assignment-1-Iris-Classification/
   ├── README.md
   ├── iris_analysis.ipynb
   ├── iris_logistic_regression.py
   |── requirements.txt
   ```

### Sample Repository URL

`https://github.com/nikhil-gurram/APR-Assignment-1-Iris-Classification`

## 🎓 Learning Outcomes

Through this assignment, the following concepts were demonstrated:

1. **Data Science Pipeline:**

   - Data loading and exploration
   - Exploratory data analysis (EDA)
   - Data preprocessing and feature scaling
   - Model training and evaluation
   - Results interpretation

2. **Machine Learning Concepts:**

   - Logistic regression algorithm
   - Multi-class classification
   - Train-test split methodology
   - Performance metrics (accuracy, precision, recall, F1-score)
   - Confusion matrix analysis

3. **Programming Skills:**

   - Python for data science
   - NumPy for numerical computations
   - Pandas for data manipulation
   - Matplotlib and Seaborn for visualization
   - Scikit-learn for machine learning

4. **Statistical Analysis:**

   - Feature correlation analysis
   - Coefficient interpretation
   - Model generalization assessment
   - Statistical significance evaluation

## 📖 References

1. **Dataset Source:**

   - Fisher, R.A. (1936). "The use of multiple measurements in taxonomic problems". Annals of Eugenics. 7 (2): 179–188.
   - UCI Machine Learning Repository: https://archive.ics.uci.edu/ml/datasets/iris

2. **Algorithm References:**

   - Hosmer, D.W., Lemeshow, S. (2000). Applied Logistic Regression, Second Edition. Wiley.
   - James, G., Witten, D., Hastie, T., Tibshirani, R. (2013). An Introduction to Statistical Learning. Springer.

3. **Libraries Documentation:**

   - Scikit-learn: https://scikit-learn.org/
   - Pandas: https://pandas.pydata.org/
   - Matplotlib: https://matplotlib.org/
   - Seaborn: https://seaborn.pydata.org/

4. **Google Dataset Search:**

   - https://datasetsearch.research.google.com/
