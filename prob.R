library(dplyr)


df <- read.table("C:\\Users\\tbaot\\OneDrive\\Máy tính\\add.csv", header = TRUE, sep = ",", stringsAsFactors = FALSE, row.names = 1)

#Preprocessing dataset
df[df == "?"] <- NA

df[, 1:3] <- lapply(df[, 1:3], function(x) as.numeric(x))

# Last column is the class label
colnames(df)[ncol(df)] <- "label"

continuous_cols <- 1:3

binary_cols <- 4:(ncol(df)-1)

df[, binary_cols] <- lapply(df[, binary_cols], function(x) as.numeric(x))

#Statisitcal 
continuous_stats <- df[, continuous_cols] %>%
  summarise(
    across(
      .cols = everything(),
      .fns = list(
        mean = ~mean(.x, na.rm = TRUE),
        median = ~median(.x, na.rm = TRUE),
        sd = ~sd(.x, na.rm = TRUE),
        min = ~min(.x, na.rm = TRUE),
        max = ~max(.x, na.rm = TRUE),
        missing = ~sum(is.na(.x))
      )
    )
  )

continuous_stats

label_stats <- table(df$label)

print("===== Class Balance =====")
print(label_stats)

class_balance_percent <- prop.table(label_stats) * 100
print("===== Class Balance (%) =====")
print(round(class_balance_percent, 2))


binary_stats <- data.frame(
  feature = names(df)[binary_cols],
  prop_ones = colMeans(df[, binary_cols], na.rm = TRUE),
  missing_count = colSums(is.na(df[, binary_cols])),
  sparsity_zeros = colMeans(df[, binary_cols] == 0, na.rm = TRUE),
  variance = apply(df[, binary_cols], 2, var, na.rm = TRUE)
)

print("===== Binary Feature Statistics (first 20 rows) =====")
print(head(binary_stats, 20))

library(VIM)
df_cont_imputed <- kNN(
  df[, continuous_cols, drop = FALSE],
  k = 5,                 # number of neighbors
  imp_var = FALSE        # do not create *_imp indicator columns
)

# replace the original continuous columns with imputed values
df[, continuous_cols] <- df_cont_imputed

# ---- Mode function for binary variables ----
getmode <- function(v) {
  uniqv <- na.omit(unique(v))
  uniqv[which.max(tabulate(match(v, uniqv)))]
}

# ---- Mode imputation for binary variables ----
for (col in binary_cols) {
  mode_val <- getmode(df[, col])
  df[, col][is.na(df[, col])] <- mode_val
}

# ===============================
# 4a. Class distribution plot
# ===============================
library(ggplot2)

ggplot(df, aes(x = label)) +
  geom_bar(fill = "steelblue") +
  ggtitle("Class Distribution: ad vs non-ad") +
  theme_minimal()

# ===============================
# 4c. Continuous features distribution
# ===============================
library(gridExtra)
continuous_plots <- lapply(1:3, function(i) {
  p1 <- ggplot(df, aes_string(x = names(df)[i])) +
    geom_histogram(bins = 30, fill = "steelblue") +
    ggtitle(paste("Histogram:", names(df)[i])) +
    theme_minimal()
  
  p2 <- ggplot(df, aes_string(y = names(df)[i])) +
    geom_boxplot(fill = "orange") +
    ggtitle(paste("Boxplot:", names(df)[i])) +
    theme_minimal()
  
  grid.arrange(p1, p2, ncol = 2)
})

library(pheatmap)
# ===============================
# 4f. Correlation heatmap (only first 3 continuous features)
# ===============================
cor_matrix <- cor(df[, 1:3])

pheatmap(cor_matrix,
         main = "Correlation Heatmap of Continuous Features",
         display_numbers = TRUE)

##Sparsity Distribution
prop_ones <- colMeans(df[, binary_cols], na.rm = TRUE)

prop_df <- data.frame(
  feature = names(df)[binary_cols],
  proportion = prop_ones
)

ggplot(prop_df, aes(x = proportion)) +
  geom_histogram(bins = 40, fill = "darkgreen") +
  ggtitle("Sparsity Distribution (Proportion of 1s per Binary Feature)") +
  theme_minimal()

names(df)[1:3] <- c("height", "width", "ratio")

cat("\n================= SCATTER: HEIGHT vs WIDTH =================\n")
p_scatter_hw <- ggplot(df, aes(x = width, y = height, color = label)) +
  geom_point(alpha = 0.5, na.rm = TRUE) +
  labs(title = "Scatter Plot: Height vs Width",
       x = "Width (pixels)",
       y = "Height (pixels)",
       color = "Class") +
  theme_minimal()

p_scatter_hw

cat("\n================= SCATTER: HEIGHT vs RATIO ==================\n")
p_scatter_hr <- ggplot(df, aes(x = ratio, y = height, color = label)) +
  geom_point(alpha = 0.5, na.rm = TRUE) +
  labs(title = "Scatter Plot: Height vs Ratio",
       x = "Ratio (height / width)",
       y = "Height (pixels)",
       color = "Class") +
  theme_minimal()

p_scatter_hr

cat("\n================= SCATTER: WIDTH vs RATIO ===================\n")
p_scatter_wr <- ggplot(df, aes(x = ratio, y = width, color = label)) +
  geom_point(alpha = 0.5, na.rm = TRUE) +
  labs(title = "Scatter Plot: Width vs Ratio",
       x = "Ratio (height / width)",
       y = "Width (pixels)",
       color = "Class") +
  theme_minimal()

p_scatter_wr

# ===============================
# 5. Applying Model and Training
# ===============================
#Scale
df[, continuous_cols] <- scale(df[, continuous_cols])

library(caret)          # train/test split
set.seed(123)
train_index <- createDataPartition(df$label, p = 0.8, list = FALSE)

train <- df[train_index, ]
test  <- df[-train_index, ]

# Remove label index
predictor_cols <- setdiff(names(df), "label")


library(e1071)          # Naive Bayes
# ==========================================
# 3. Naive Bayes Model
# ==========================================
nb_model <- naiveBayes(label ~ ., data = train)

# Predictions
nb_pred <- predict(nb_model, newdata = test)

# Accuracy
nb_accuracy <- mean(nb_pred == test$label)

cat("===== Naive Bayes Accuracy =====\n")
print(nb_accuracy)

# ==========================================
# 4. Logistic Regression Model
# ==========================================
# But we follow your requirement as a statistical inference exercise.

train$label <- ifelse(train$label == "ad.", 1, 0)
test$label <- ifelse(test$label == "ad.", 1, 0)

logit_model <- glm(label ~ ., data = train, family = binomial)

cat("\n===== Logistic Regression Summary =====\n")
print(summary(logit_model))

logit_prob <- predict(logit_model, newdata = test, type = "response")
logit_pred <- ifelse(logit_prob > 0.5, 1, 0)

logit_accuracy <- mean(logit_pred == test$label)

cat("\n===== Logistic Regression Accuracy =====\n")
print(logit_accuracy)

logit_pred <- factor(logit_pred, levels = c(0, 1))
test$label <- factor(test$label, levels = c(0, 1))

cm <- confusionMatrix(logit_pred, test$label)

TP <- cm$table[2, 2]
FP <- cm$table[2, 1]
FN <- cm$table[1, 2]

precision <- TP / (TP + FP)
recall    <- TP / (TP + FN)
f1_score  <- 2 * precision * recall / (precision + recall)

print(f1_score)

# ==========================================
# 6. Parameter Significance Tests (Statistical Inference)
# ==========================================

library(pscl)    
# logistic regression diagnostics

# 6.1 Wald tests (from summary)
cat("\n===== Wald Tests (Coefficient Significance) =====\n")
coef_summary <- summary(logit_model)$coefficients
print(coef_summary)

# 6.4 Pseudo R² (McFadden)
cat("\n===== McFadden Pseudo R² =====\n")
print(pR2(logit_model))



