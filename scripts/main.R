#Package Installation
install.packages("tidyverse")
install.packages("rpart")
install.packages("rpart.plot")
install.packages("rsample")
install.packages("broom")
install.packages("mgcv")
install.packages("ranger")
install.packages("yardstick")
install.packages("knitr")

# Convert the R script to main.Rmd without knitting it to a report
knitr::spin("scripts/main.R", knit = FALSE, format = "Rmd")
rmarkdown::render("scripts/main.Rmd")

#Libary Installation
library(tidyverse)
library(rsample)
library(broom)
library(rpart)
library(rpart.plot)
library(mgcv)
library(ranger)
library(yardstick)


#

#---- Data Preparation ----#
# Pipeline operator to read the CSV file
earnings <- read_csv("data/earnings.csv") |>
  # Remove rows with missing values in the earnings column
  drop_na(earnings) |>
  # Convert specified columns to factors for categorical analysis
  mutate(across(c(sex, race, education, is_hispanic), as.factor))

# Show a small sample of the earnings data
print(head(earnings, 6))


# Set the seed for reproducibility
set.seed(24184)

# Split the dataset into training and testing sets with an 80-20 ratio
split <- initial_split(earnings, prop = 0.8)

# Extract the training and testing datasets from the split
earn_train <- training(split)
earn_test  <- testing(split)


#---- Initial Modeling ----#
# 1.1 Fit a linear model of height, age and, sex to predict earnings.

# Fit a linear regression model using height, age, and sex to predict earnings
lm_base <- lm(earnings ~ height + age + sex, data = earn_train)
summary(lm_base)
plot(lm_base, which = 1)

# Generate predictions for both the training and testing datasets
bind_rows(
  earn_train |> mutate(pred = predict(lm_base, earn_train), split = "Train"),
  earn_test  |> mutate(pred = predict(lm_base, earn_test),  split = "Test")
) |>
  group_by(split) |>
  metrics(truth = earnings, estimate = pred) |>
  pivot_wider(names_from = .metric, values_from = .estimate)

# 1.2 Decicion Tree Model
tree_base <- rpart(
  earnings ~ height + age + sex + education + race + is_hispanic,
  data = earn_train, method = "anova"
)

rpart.plot(tree_base, roundint = FALSE, digits = 3)

# 1.3 AI Critique
# Transcript of the AI conversation

# User:
# Submit a critique of the working linear model.
# Using Copilot Fusion running in VS Code.

# AI:
# The model finds statistically significant associations: holding the other
# variables constant, height, age, and sex are each related to earnings in this
# training sample. But statistical significance does not mean the model predicts
# well.
#
# Limited explanatory power: R-squared is 0.162, so the model accounts for about
# 16 percent of the variation in training earnings.
#
# Substantial typical error: The residual standard error is 18.42 earnings units
# Maximum residual (173.97) is much larger than the maximum negative residual
# (-42.48), suggesting some observations are poorly predicted, possibly high
# earners.
#
# Simple assumptions: The model assumes age and height have linear, additive
# effects, with no interactions. The summary alone cannot confirm whether those
# assumptions hold.
#
# Generalization is still unknown from this output: These are training results.
# Compare the test-set metrics from your script before judging out-of-sample
# performance.
#
# One improvement to try: Add education as a predictor, as it may explain
# earnings variation not captured by height, age, or sex. Compare the expanded
# model's test-set RMSE and R-squared against this baseline using the same split
# better training fit alone would not demonstrate an improvement.

# Building on the interaction model by adding education
lm_edu_inter <- lm(earnings ~ height * sex + age + education, data = earn_train)
# Linear model summary
summary(lm_edu_inter)

# NEW STEP: Add race & is_hispanic, plus a smooth spline for age
lm_full_lin <- lm(
  earnings ~ height * sex + splines::ns(age, df = 4) +
    education + race + is_hispanic,
  data = earn_train
)

#Linear model summary
summary(lm_full_lin)

# Compare test-set RMSE and R² against your previous model
earn_test |>
  mutate(
    pred_prev = predict(lm_edu_inter, newdata = earn_test),
    pred_next = predict(lm_full_lin, newdata = earn_test)
  ) |>
  pivot_longer(
    c(pred_prev, pred_next),
    names_to = "model", values_to = "pred"
  ) |>

  group_by(model) |>
  metrics(truth = earnings, estimate = pred) |>
  pivot_wider(names_from = .metric, values_from = .estimate)


#---- Buildling A Better Model Working Machine Learner ----#
# 2.1

# Log-transform earnings to help stabilize variance and improve model fit.
# Filter out non-positive earnings because their logarithms are undefined.
lm_b <- lm(
  log(earnings) ~ height + age + sex + education,
  data = earn_train |> filter(earnings > 0)
)
summary(lm_b)
plot(lm_b, which = 1)

# Converts the predictions back to the original scale by exponentiating them
broom::tidy(lm_b, conf.int = TRUE) |>
  filter(term != "(Intercept)") |>
  mutate(
    increment = if_else(term == "height", 0.1, 1),
    comparison = if_else(
      term == "height", "per 10 cm", "per unit / vs. reference"
    ),
    percent_change = 100 * (exp(estimate * increment) - 1),
    percent_low = 100 * (exp(conf.low * increment) - 1),
    percent_high = 100 * (exp(conf.high * increment) - 1)
  ) |>
  select(term, comparison, percent_change, percent_low, percent_high)



# Include a height-by-sex interaction to allow the estimated relationship
# between height and earnings to differ by sex.
interaction_m <- lm(earnings ~ height * sex + age + education,
  data = earn_train |> filter(earnings > 0)
)

summary(interaction_m)

broom::tidy(interaction_m, conf.int = TRUE) |>
  filter(term != "(Intercept)") |>
  mutate(
    increment = if_else(term == "height", 0.1, 1),
    comparison = if_else(
      term == "height", "per 10 cm", "per unit / vs. reference"
    ),
    percent_change = 100 * (exp(estimate * increment) - 1),
    percent_low = 100 * (exp(conf.low * increment) - 1),
    percent_high = 100 * (exp(conf.high * increment) - 1)
  ) |>
  select(term, comparison, percent_change, percent_low, percent_high)

#Compare test set RMSE and R² against your previous model
train_pos <- earn_train |> filter(earnings > 0)
test_pos  <- earn_test  |> filter(earnings > 0)

# Fit linear and log-linear models on the positive earnings subset
linear_model <- lm(
  earnings ~ height + age + sex + education,
  data = train_pos
)

log_model <- lm(
  log(earnings) ~ height + age + sex + education,
  data = train_pos
)

# Smearing correction helps convert log predictions back to expected earnings
smearing_factor <- mean(exp(residuals(log_model)))

# Compare the predictions of both models on the test set
comparison <- tibble(
  actual = test_pos$earnings,
  linear = predict(linear_model, newdata = test_pos),
  log_model = exp(predict(log_model, newdata = test_pos)) * smearing_factor
)

# Calculate RMSE, MAE, and R-squared for both models
comparison |>
  pivot_longer(-actual, names_to = "model", values_to = "predicted") |>
  group_by(model) |>
  summarise(
    RMSE = sqrt(mean((actual - predicted)^2)),
    MAE = mean(abs(actual - predicted)),
    R_squared = 1 - sum((actual - predicted)^2) /
      sum((actual - mean(actual))^2),
    .groups = "drop"
  )


# The small score difference doesnt make one model a clear winner.
# Neither model predicts earnings well, as evidenced by the low R-squared values
# Switching to the log model didnt noticeably improve the guesses

# Notes about model adjustments and statistical integrity:
# There is an important distinction between improving a statistical model and
# changing the data to obtain a more desirable result.
#
# - Removing comparisons because they produce undesirable results can
#   introduce selection bias; it does not resolve model limitations.
# - A log transformation is legitimate when justified by the data, but it
#   changes the outcome scale and how results are interpreted.
# - Removing observations requires a defensible reason, such as a measurement
#   error, rather than a desire to improve statistical significance.
#
# To improve the model while retaining valid observations:
# - Investigate residuals and model assumptions.
# - Test alternative model specifications.
# - Compare predictive performance using cross-validation.
# - Report uncertainty and limitations.
#
# Select a model appropriate for the data rather than modifying data to obtain
# a preferred result.