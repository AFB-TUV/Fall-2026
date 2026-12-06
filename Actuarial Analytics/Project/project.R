#first, set the working directory appropriately --- commented out because it will vary across file structures!
setwd("~/Actuarial Science/Fall 2026/Actuarial Analytics/Project")

#let's load some packages
#plotting
library(ggplot2)
#correlation plots
library(corrplot)
#VIF functions
library(car)
#test criteria packages
library(ISLR)
library(MASS)
library(leaps)
#calculate rmse
library(Metrics)

#read in the data using native R functions
insurance <- read.csv("insurance.csv")
#always check the summary first
summary(insurance)

#summary reveals that the dataset has one response of interest to insurers: expenses.
#let's assume we're trying to build models that predict expenses based on characteristics of insured persons

#convert categorical variables to factors
insurance$sex <- as.factor(insurance$sex)
insurance$region <- as.factor(insurance$region)
insurance.smoker <- as.factor(insurance$smoker)

#split the data set; set a random seed, then randomly assign points to each set and verify
set.seed(42)

sample <- sample(c(TRUE, FALSE), nrow(insurance), replace=TRUE, prob=c(0.7,0.3))
train  <- insurance[sample, ]
test   <- insurance[!sample, ]

#begin by running a basic regression with all variables to see if something stands out
mlr_full = lm(expenses ~ ., data = train)
summary(mlr_full)

#age, BMI, the number of children, and being a smoker seem to be significant variables here.
#gender being non-significant could be surprising based on my knowledge of real-world data, but there is no a priori reason for it to be significant
#notably it is so insignificant (p ~= 0.45) that there is strong evidence here that it doesn't matter
#region being insignificant is not surprising given that geographic area shouldn't necessarily lead to a particular health outcome.
#southeast is closest to significant, which could be picking up on correlation with other variables in the dataset (BMI?)

vif(mlr_full)

#VIF test does not pick up on major collinearities.

#let's now try looking for the best subset model
#the dataset is small enough that this should be computationally reasonable

bestsub = regsubsets(expenses ~ ., data = train, method = "exhaustive", nvmax = 11)
bestsub_summ = summary(bestlin)
#go through adjusted R^2, AIC, and BIC to see what each picks for the best model
bestsub_summ$adjr2
which.max(bestsub_summ$adjr2)
coef(bestsub, 7)
#adjusted R^2 keeps everything except one of the region factors, so it effectively recommends keeping everything

which.min(bestsub_summ$cp)
#AIC recommends the same

which.min(bestsub_summ$bic)
coef(bestsub, 4)
#BIC drops the regional factors and gender
#This is consistent with what we'd expect if we dropped the insignificant coefficients from the linear model
#With no other diagnostics this looks like the strongest candidate

#let's also compare forward and backwards selection

mlr_null = lm(expenses ~ 1, data = train)
summary(mlr_null)

#backwards selection with AIC
aic.back = stepAIC(mlr_full, direction = "backward")
summary(aic.back)
bic.back = stepAIC(mlr_full, direction = "backward", k = log(nrow(train)))
summary(bic.back)

aic.fwd = stepAIC(mlr_null, direction = "forward", scope = list(upper = mlr_full, lower = mlr_null))
summary(aic.fwd)
bic.fwd = stepAIC(mlr_null, direction = "forward", k = log(nrow(train)), scope = list(upper = mlr_full, lower = mlr_null))
summary(bic.fwd)

aic.mixed = stepAIC(mlr_null, direction = "both", scope = list(upper = mlr_full, lower = mlr_null))
summary(aic.mixed)
bic.mixed = stepAIC(mlr_null, direction = "both", k = log(nrow(train)), scope = list(upper = mlr_full, lower = mlr_null))
summary(bic.mixed)
#all three procedures with AIC pick the model previously identified as the strongest candidate
#This is a strong indicator that this model is actually the best overall
#Using BIC all three methods pick a model that drops region, gender, and children
#This model makes intuitive sense (it is not clear why having children should add to expenses without more information)
#however, without more information, I am more inclined towards the first model.

#Let's now examine the candidate models more closely.
#full model
summary(mlr_full)

#four predictors
mlr_four = lm(expenses ~ age + bmi + children + smoker, data = train)
summary(mlr_four)

#three predictors
mlr_three = lm(expenses ~ age + bmi + smoker, data = train)
summary(mlr_three)

#children still looks fairly significant in model four (at p = 5% or 2% but not p = 1%)
#further evidence for keeping it in the model
#the strongest argument to drop it is parsimony -- it simplifies the model and there is no a priori strong reason to include it
#looking more closely, adding children to the model does not change the other coefficeients much, so it is easier to include it
#so far, it seems like someone who does not like children in the model can simply ignore the variable
#all other variables are clearly significant and obvious why they matter.
#health risks increase with age, bmi, and smoking, so it makes sense that increasing them causes expenses to increase

#let's now look at how the model performs on our test data!
#without test data, I would pick mlr_four here. Let's see if the test data gives me pause on that.

predict_full <- predict(mlr_full, newdata = test)
rmse(test$expenses, predict_full)

predict_four <- predict(mlr_four, newdata = test)
rmse(test$expenses, predict_four)

predict_three <- predict(mlr_three, newdata = test)
rmse(test$expenses, predict_three)

#all three models have a very similar RMSE, indicating that they all fit the test data about equally well.
#This is the best argument for picking mlr_three (it is about as good a fit on a more parsimonious model)
#However, I would lean towards keeping mlr_four since children does appear to be an impactful variable


#let's now move to model diagnostics
#start by testing for heteroscedasticity
bptest(mlr_full)
bptest(mlr_four)
bptest(mlr_three)

#Breusch-Pagan test clearly indicates heteroscedasticity here
#now let's look at some graphs. At this point I am fairly settled on mlr_four, so let's restrict the analysis to it

autoplot(mlr_four, which = 1) # residuals vs. fitted - heteroscedasticity, non-normality, large outliers
autoplot(mlr_four, which = 2) # normal QQ plot
autoplot(mlr_four, which = 3) # scale location (fitted vs std resid) - similar to 1st, easier to spot outliers
autoplot(mlr_four, which = 4) # Cook's distance - high influence points
autoplot(mlr_four, which = 5) # residuals vs. leverage - high leverage, outliers (maybe combine into influence), heteroscedasticity
autoplot(mlr_four, which = 6) # Cook's vs leverage - high leverage, high influence

#there are no points that seem problematic -- Cook's Distance caps out at less than 0.05
#the one issue is that there appears to be some non-normality. We may want to look at some variable transformations for the GLM portion.


