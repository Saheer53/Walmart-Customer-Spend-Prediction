# Predicting Customer Spend at a Shopping Mall

This project was part of a machine learning challenge focused on predicting customer spending at a shopping mall. The dataset contained 131 independent variables (demographic, behavioral, and transactional features) with the target variable being spend.

# Approach

# Data Preprocessing:

Removed irrelevant variables (X51, X109)

Separated target variable spend

Standardized features (centering & scaling) 

# Feature Selection:
Applied Recursive Feature Elimination (RFE) with 10-fold cross-validation to select the most important features and reduce dimensionality. 

# Model Training:
Used Ridge Regression with cross-validation to tune the regularization parameter (lambda). Optimal lambda was 0, reducing to Linear Regression, which performed best. 

# Results

Cross-validation RMSE: 0.0029

Kaggle Leaderboard Rank: 3rd place with a score of 0.00013

Demonstrated strong generalization on unseen test data 

# Future Work

Explore ensemble methods (Random Forest, Gradient Boosting) and deep learning approaches, along with advanced feature engineering, to further improve performance.
