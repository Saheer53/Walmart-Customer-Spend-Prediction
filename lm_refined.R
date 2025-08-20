install.packages("caret")
library(caret)

# Load data
train_data <- read.csv(file.choose())
test_data <- read.csv(file.choose())
train_data <- train_data[, !colnames(train_data) %in% c("X51", "X109")]
test_data <- test_data[, !colnames(test_data) %in% c("X51", "X109")]

# Preprocess data
y_train <- train_data$spend
X_train <- train_data[, !colnames(train_data) %in% c("Id", "spend")]
X_test <- test_data[, !colnames(test_data) %in% c("Id")]
test_ids <- test_data$Id

# Scale the data
preprocess_params <- preProcess(X_train, method = c("center", "scale"))
X_train_scaled <- predict(preprocess_params, X_train)
X_test_scaled <- predict(preprocess_params, X_test)

# Create a trainControl object to specify cross-validation settings
cv_control <- trainControl(method = "cv", number = 10, savePredictions = "final", classProbs = FALSE, summaryFunction = defaultSummary)

# Use Recursive Feature Elimination (RFE) for feature selection
set.seed(123)
lm_rfe <- rfe(X_train_scaled, y_train, sizes = 1:ncol(X_train_scaled), rfeControl = rfeControl(functions = lmFuncs, method = "cv", number = 10))

# Train a ridge regression model with the selected features
ridge_model_cv <- train(x = X_train_scaled[, lm_rfe$optVariables], y = y_train, method = "ridge", trControl = cv_control)

# Make predictions on the test set
p_test <- predict(ridge_model_cv, X_test_scaled[, lm_rfe$optVariables])

# Create submission file
submission <- data.frame(Id = test_ids, Expected = p_test)
colnames(submission) <- c('Id', 'Expected')
setwd("/Users/shaiksaheer/Desktop/2023_ML_Challenge")
write.csv(submission, 'submission.csv', row.names = FALSE)


