install.packages("pracma")
install.packages("glmnet")
library(pracma)
library(glmnet)

# Load data
train_data <- read.csv(file.choose())
test_data <- read.csv(file.choose())
non_numeric_columns <- sapply(train_data, function(x) !is.numeric(x))
if (any(non_numeric_columns)) {
  non_numeric_colnames <- names(train_data)[non_numeric_columns]
  cat("Non-numeric columns found:", non_numeric_colnames, "\n")
}
train_data <- train_data[, !colnames(train_data) %in% c("X51", "X109")]
test_data <- test_data[, !colnames(test_data) %in% c("X51", "X109")]

# Preprocess data
y_train <- train_data$spend  # Extract target variable 'spend'
X_train <- train_data[, !colnames(train_data) %in% c("Id", "spend")]
X_train <- as.matrix(X_train)
X_test <- test_data[, !colnames(test_data) %in% c("Id")]  # Extract independent variables
test_ids <- test_data$Id  # Extract 'Id' column for submission
omp <- function(X, y, k) {
  n <- ncol(X)
  residual <- y
  coef <- matrix(0, n, 1)
  supp <- c()
  
  for (i in 1:k) {
    # Find the column index with the highest correlation
    correlations <- abs(t(X) %*% residual)
    idx <- which.max(correlations)
    
    # Update support set
    supp <- union(supp, idx)
    
    # Fit a linear model with the support set
    fit <- lm(y ~ X[, supp] - 1)
    
    # Update coefficients
    coef[supp] <- coef(fit)
    
    # Update residual
    residual <- y - X %*% coef
  }
  
  return(coef)
}
# Initialize variables
best_k <- 0
best_rmse <- Inf

# Cross-validation to find the best k value
for (k in 1:ncol(X_train)) {
  # Train OMP model
  coef <- omp(X_train, y_train, k)
  
  # Calculate the root mean squared error (RMSE) on training set
  y_pred <- X_train %*% coef
  rmse <- sqrt(mean((y_train - y_pred)^2))
  
  # Update the best k value
  if (rmse < best_rmse) {
    best_k <- k
    best_rmse <- rmse
  }
}
final_coef <- omp(X_train, y_train, best_k)
X_test <- as.matrix(X_test)
p_test <- X_test%*% final_coef
submission <- data.frame(Id = test_ids, Expected = p_test)
colnames(submission) <- c('Id', 'Expected')
setwd("/Users/shaiksaheer/Desktop/2023_ML_Challenge")
fwrite(submission, 'submission.csv', row.names = FALSE)
















