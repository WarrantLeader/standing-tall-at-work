library(tidyverse)

earnings <- read_csv("data/earnings.csv") |>
  drop_na(earnings)

set.seed(24184)
glimpse(earnings)

# 1 Initial Modeling
# 1.1 Fit a linear model of height, age and, sex to predict earnings.
model1 <- lm(earnings ~ height + age + sex, data = earnings)
