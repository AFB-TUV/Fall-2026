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
library(lmtest)
library(MASS)
library(leaps)
library(ggfortify)
#calculate rmse
library(Metrics)
#KNN algorithm stuff
library(class)
library(FNN)
library(dplyr)
#tweedie distribution
library(statmod)

#read in the data using native R functions
insurance <- read.csv("insurance.csv")
#always check the summary first
summary(insurance)

#summary reveals that the dataset has one response of interest to insurers: expenses.
#let's assume we're trying to build models that predict expenses based on characteristics of insured persons

#convert categorical variables to factors
insurance$sex <- as.factor(insurance$sex)
insurance$region <- as.factor(insurance$region)
insurance$smoker <- as.factor(insurance$smoker)

#We could also convert children to a categorical variable here (it is a discrete factor -- can't have half a child)
#However, it seems better modeled as continuous to enforce some monotonicity.
#This came up during modelling as important and it seems like it might be overfitting the data as a categorical.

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
bestsub_summ = summary(bestsub)
#go through adjusted R^2, AIC, and BIC to see what each picks for the best model
bestsub_summ$adjr2
which.max(bestsub_summ$adjr2)
coef(bestsub, 7)
#adjusted R^2 keeps everything except one of the region factors, so it effectively recommends keeping everything

which.min(bestsub_summ$cp)
#AIC recommends the same

which.min(bestsub_summ$bic)
coef(bestsub, 4)
#BIC drops the regional factors and gender; it also only keeps one child factor
#This is consistent with what we'd expect if we dropped the insignificant coefficients from the linear model
#With no other diagnostics this looks like the strongest candidate (after we add in the other children factors)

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

#now we try some k-nearest neighbors modelling
#first we need to convert our factors to numeric variables for KNN regression to work
#let's just remake our test dataset here

set.seed(42)
insurance_knn <- insurance
insurance_knn$sex <- as.numeric(insurance_knn$sex)
insurance_knn$region <- as.numeric(insurance_knn$region)
insurance_knn$smoker <- as.numeric(insurance_knn$smoker)

sample_knn <- sample(c(TRUE, FALSE), nrow(insurance_knn), replace=TRUE, prob=c(0.7,0.3))
knn_train  <- insurance_knn[sample_knn, ]
knn_test   <- insurance_knn[!sample_knn, ]

knn_train.x <- select(knn_train, c("age", "sex", "bmi", "children", "smoker", "region"))
knn_test.x <- select(knn_test, c("age", "sex", "bmi", "children", "smoker", "region"))

knn.5 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 5)
rmse(knn_test$expenses, knn.5$pred)

knn.10 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 10)
rmse(knn_test$expenses, knn.10$pred)

knn.15 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 15)
rmse(knn_test$expenses, knn.15$pred)

knn.16 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 16)
rmse(knn_test$expenses, knn.16$pred)

knn.17 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 17)
rmse(knn_test$expenses, knn.17$pred)

knn.18 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 18)
rmse(knn_test$expenses, knn.18$pred)

knn.19 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 19)
rmse(knn_test$expenses, knn.19$pred)

knn.20 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 20)
rmse(knn_test$expenses, knn.20$pred)

knn.21 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 21)
rmse(knn_test$expenses, knn.21$pred)

knn.22 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 22)
rmse(knn_test$expenses, knn.22$pred)

knn.23 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 23)
rmse(knn_test$expenses, knn.23$pred)

knn.24 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 24)
rmse(knn_test$expenses, knn.24$pred)

knn.25 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 25)
rmse(knn_test$expenses, knn.25$pred)

knn.30 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 30)
rmse(knn_test$expenses, knn.30$pred)

knn.50 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 50)
rmse(knn_test$expenses, knn.50$pred)

knn.75 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 75)
rmse(knn_test$expenses, knn.75$pred)

knn.100 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 100)
rmse(knn_test$expenses, knn.100$pred)

knn.500 <- knn.reg(train = knn_train.x, test = knn_test.x, y = knn_train$expenses, k = 500)
rmse(knn_test$expenses, knn.500$pred)

#Going by RMSE, all these KNN models appear to do about the same (very badly!)
#The best one we find is at k = 19, but realistically the differences are small enough that it shouldn't matter much
#The KNN RMSE also does not appear to be monotonic, so it is hard to find an optimal k without testing several values
#Theoretically we could try a loop here to find the best KNN given all of them.
#However, the non-monotonicity would mean we have to loop over all possible k!
# There is little indication it is worth the computational resources to do so.

#GLM section
#let's start by restating mlr_four as a GLM

glm_mlr <- glm(expenses ~ age + bmi + children + smoker, data = train, family = gaussian(link = "identity"))
summary(glm_mlr)

#this is of course the same model that we found before
#now let's try to address the non-normality and heteroscedasticity issues
#let's first try modelling expenses as lognormal

glm_exp <- glm(expenses ~ age + bmi + children + smoker, data = train, family = gaussian(link = "log"))
summary(glm_exp)

predict_exp <- predict(glm_exp, newdata = test)
rmse(test$expenses, predict_exp)

#this does not actually do what we want, upon further research.
#(I leave this in for documentation purposes)
#let's instead transform the y value:

glm_ln <- glm(log(expenses) ~ age + bmi + children + smoker, data = train, family = gaussian(link = "log"))
summary (glm_ln)

predict_ln <- predict(glm_ln, newdata = test)
rmse(test$expenses, predict_ln)

#I thought this was weird that the RMSE was so large
#however, further research suggests that I have to do a transformation to get the right RMSE
#Idea: transform the predictors back to lognormal variables

rmse(test$expenses, exp(predict_ln + 0.5*summary(glm_ln)$dispersion))
#once again the RMSE hates this! huh.

#this is (presumably) insurance data, so let's try modelling expenses with a Tweedie distribution
#this makes less sense than usual since this data has no zeros in expenses, but let's see what happens

glm_tweedie <- glm(expenses ~ age + bmi + children + smoker, data = train, family = tweedie(var.power = 1.5, link.power = 0))
summary(glm_tweedie)

predict_tweedie <- predict(glm_tweedie, newdata = test)
rmse(test$expenses, predict_tweedie)
rmse(test$expenses, exp(predict_tweedie))

#both of these do much worse than the original! so it appears that the linear model may be better than transforming the response
#I am not sure if I did the RMSE transformation here correctly
#however, it still appears to be worse than the linear model
#let's look at expenses more closely

plot(insurance$expenses)
hist(insurance$expenses)
boxplot(insurance$expenses)

#this certainly looks like an exponential response! 

#try gamma?
#it should make less sense (no zeros in the expense distribution . . . )
#but worth a try

glm_gamma <- glm(expenses ~ age + bmi + children + smoker, data = train, family = Gamma(link = "log"))
summary(glm_gamma)

predict_gamma <- predict(glm_gamma, newdata = test)
rmse(test$expenses, predict_gamma)
rmse(test$expenses, exp(predict_gamma))

glm_gamma_inv <- glm(expenses ~ age + bmi + children + smoker, data = train, family = Gamma(link = "inverse"))
summary(glm_gamma_inv)

predict_gamma_inv <- predict(glm_gamma, newdata = test)
rmse(test$expenses, predict_gamma_inv)
rmse(test$expenses, exp(predict_gamma_inv))

#what if we instead transform the data directly before plotting?

plot(log(insurance$expenses))
hist(log(insurance$expenses))
boxplot(log(insurance$expenses))

#this does look very normal after a transformation . . .
#at my wit's end, I try something that I know should not produce anything different

mlr_ln = lm(log(expenses) ~ age + bmi + children + smoker, data = train)
summary(mlr_ln)

predict_mlr_ln <- predict(mlr_ln, newdata = test)
rmse(test$expenses, predict_mlr_ln)

#once again we do worse at predicting than we did with the naive linear regression
#let's try the autoplot diagnostics again?

autoplot(mlr_ln, which = 1) # residuals vs. fitted - heteroscedasticity, non-normality, large outliers
autoplot(mlr_ln, which = 2) # normal QQ plot
autoplot(mlr_ln, which = 3) # scale location (fitted vs std resid) - similar to 1st, easier to spot outliers
autoplot(mlr_ln, which = 4) # Cook's distance - high influence points
autoplot(mlr_ln, which = 5) # residuals vs. leverage - high leverage, outliers (maybe combine into influence), heteroscedasticity
autoplot(mlr_ln, which = 6) # Cook's vs leverage - high leverage, high influence

#There are two distinct clumps of residuals
#one is clustered around 0 as we'd expect from something normal
#one is linear with a different slope, which could mean it needs a different slope?
#the most obvious indicator that could cause this is the smoker variable
#plotting residuals separated by smoker status:

residualPlots(mlr_ln, terms = ~ 1, fitted = TRUE, groups = "smoker")

#the smokers are all very clearly closer to zero and lie on a different line
#this suggests that the smokers have a different slope as well as intercept! 
#essentially, it looks like we have a dataset of low-risk and high-risk individuals
#there is a clear low-risk and high-risk pattern
#our data fits the low-risk well but not the high-risk group
#let's also try plotting residuals for BMI since that could also predict high risk

mlr_smoke <- lm(log(expenses) ~ smoker, data = train)
mlr_BMI <- lm(log(expenses) ~ bmi, data = train)
plot(fitted(mlr_BMI), resid(mlr_BMI))
plot(fitted(mlr_smoke), resid(mlr_smoke))

#these look fairly normal once we log-transform expenses
#BMI in particular looks normal so it's probably fine
#smoking has distinctly different variances, so maybe that's the issue?

#let's check the other variables for completeness

mlr_children <- lm(log(expenses) ~ children, data = train)
mlr_age <- lm(log(expenses) ~ age, data = train)
plot(fitted(mlr_children), resid(mlr_children))
plot(fitted(mlr_age), resid(mlr_age))

#both of these display a mild funnel shape, possibly indicating some sort of non-normality
#however, neither is as strong as the graph for smokers

#let's look at the residual plot by children, for completeness

residualPlots(mlr_ln, terms = ~ 1, fitted = TRUE, groups = "children")

#these are all over the graph, as expected. Nothing like the smoking pattern.
#there is maybe a pattern where having more children causes the residuals to increase
#however, it is nothing as strong as the smoker's graph.

#it seems like smoking might be a problem variable as-is.
#let's look at a version of mlr_four where everything is interacted with smoking
mlr_four_smoke <- lm(expenses ~ age + bmi + children + smoker + age*smoker + bmi*smoker + children*smoker, data = train)
summary(mlr_four_smoke)

predict_smoke <- predict(mlr_four_smoke, newdata = test)
rmse(test$expenses, predict_smoke)

#this model makes BMI no longer significant!
#what matters is the interaction of BMI with smoking
#let's confirm by deleting the other interaction terms

mlr_four_smokebmi <- lm(expenses ~ age + bmi + children + smoker + bmi*smoker, data = train)
summary(mlr_four_smokebmi)

predict_smokebmi <- predict(mlr_four_smokebmi, newdata = test)
rmse(test$expenses, predict_smokebmi)

#and if we log expenses:
mlr_four_ln_smokebmi <- glm(log(expenses) ~ age + bmi + children + smoker + bmi*smoker, family = gaussian(link = "identity"), data = train)
summary(mlr_four_ln_smokebmi)

predict_ln_smokebmi <- predict(mlr_four_ln_smokebmi, newdata = test)
#rmse(test$expenses, predict_ln_smokebmi)
rmse(test$expenses, exp(predict_ln_smokebmi + 0.5*summary(mlr_four_ln_smokebmi)$dispersion))

#still worse than the linear model at predicting . . . let's now look at residuals again?
autoplot(mlr_four_ln_smokebmi, which = 1) # residuals vs. fitted - heteroscedasticity, non-normality, large outliers
residualPlots(mlr_four_ln_smokebmi, terms = ~ 1, fitted = TRUE, groups = "smoker")

#very similar pattern to before. 
#The model with the untransformed response does have higher R^2
#so maybe it is just correct, even though the diagnostics look wrong???

#it should not matter, but let's look at the model with the children variable removed
mlr_three_ln_smokebmi <- glm(log(expenses) ~ age + bmi + smoker + bmi*smoker, family = gaussian(link = "identity"), data = train)
mlr_three_smokebmi <- lm(expenses ~ age + bmi + smoker + bmi*smoker, data = train)

summary(mlr_three_ln_smokebmi)
summary(mlr_three_smokebmi)

predict_three_ln_smokebmi <- predict(mlr_three_ln_smokebmi, newdata = test)
predict_three_smokebmi <- predict(mlr_three_smokebmi, newdata = test)

rmse(test$expenses, exp(predict_three_ln_smokebmi + 0.5*summary(mlr_three_ln_smokebmi)$dispersion))
rmse(test$expenses, predict_three_smokebmi)

#as expected, this performs similarly, and the untransformed response is better
#So the GLMs we're looking are these:

glm_final_linear <- glm(expenses ~ age + bmi + children + smoker + bmi*smoker, family = gaussian(link = "identity"), data = train)
glm_final_lognormal <- glm(log(expenses) ~ age + bmi + children + smoker + bmi*smoker, family = gaussian(link = "identity"), data = train)
glm_final_gamma <- glm(expenses ~ age + bmi + children + smoker + bmi*smoker, family = Gamma(link = "log"), data = train)

summary(glm_final_linear)
summary(glm_final_lognormal)
summary(glm_final_gamma)

predict_linear <- predict(glm_final_linear, newdata = test)
rmse(test$expenses, predict_linear)

predict_lognormal <- predict(glm_final_lognormal, newdata = test)
rmse(test$expenses, exp(predict_lognormal + 0.5*summary(glm_final_lognormal)$dispersion))

predict_gamma <- predict(glm_final_gamma, newdata = test)
rmse(test$expenses, exp(predict_gamma))

#RMSE still appears to be an issue, though significantly less than the MLR models
#However, the AIC appears to be significantly smaller on the lognormal model than the others
#This indicates to me that the lognormal model is significantly better

#what about if I remove children?

glm_lognormal_three <- glm(log(expenses) ~ age + bmi + smoker + bmi*smoker, family = gaussian(link = "identity"), data = train)
summary(glm_lognormal_three)

#The AIC of the model with children is significantly smaller, so it may be better
#Let's check BIC

BIC(glm_final_lognormal)
BIC(glm_lognormal_three)

#BIC is still smaller for the model with children despite the harsher penalty
#Therefore, I think it is the better model in this case.

#I am fairly comfortable recommending glm_final_lognormal here
#However, given the limited number of variables, let's try a version where we include every possible interaction
#(we would not do this in a more complicated setting where it was not computationally feasible!)

glm_full <- glm(log(expenses) ~ age + bmi + children + smoker + age*bmi + age*children + age*smoker + bmi*children + bmi*smoker + children*smoker, family = gaussian(link = "identity"), data = train)
summary(glm_full)

#the significant interaction terms here seem to be children*smoker and age*children and age*smoker
#let's cut the model to those and see what happens

glm_interactions <- glm(log(expenses) ~ age + bmi + children + smoker + children*smoker + age*children + age*smoker + bmi*smoker, family = gaussian(link = "identity"), data = train)
summary(glm_interactions)

#these variables all look significant and the AIC is much lower. Let's compare BIC:

BIC(glm_full)
BIC(glm_interactions)

#BIC has a much larger penalty, but still an improvement on the more parsimonious model
#Let's check RMSE

predict_full <- predict(glm_full, newdata = test)
rmse(test$expenses, exp(predict_full + 0.5*summary(glm_full)$dispersion))

predict_interactions <- predict(glm_interactions, newdata = test)
rmse(test$expenses, exp(predict_interactions + 0.5*summary(glm_interactions)$dispersion))

#the RMSE is way down here, though still worse than the linear model.
#let's compare a linear model of each:

glm_full_lin <- glm(expenses ~ age + bmi + children + smoker + age*bmi + age*children + age*smoker + bmi*children + bmi*smoker + children*smoker, family = gaussian(link = "identity"), data = train)
summary(glm_full_lin)

glm_interactions_lin <- glm(expenses ~ age + bmi + children + smoker + children*smoker + age*children + age*smoker + bmi*smoker, family = gaussian(link = "identity"), data = train)
summary(glm_interactions_lin)

predict_full_lin <- predict(glm_full_lin, newdata = test)
rmse(test$expenses, predict_full_lin)

predict_interactions_lin <- predict(glm_interactions_lin, newdata = test)
rmse(test$expenses, predict_interactions_lin)

#let's also examine the BIC
BIC(glm_full_lin)
BIC(glm_interactions_lin)

#these BICs are terrible compared to the previous BICs!
#this matches with the AIC and makes me skeptical of them

#Overall, the linear models with interactions perform comparably to the linear model in RMSE without the interaction terms
#However, they significantly improve the lognormal model!
#The lognormal model's diagnostics are better and the theory feels much more sound
#Therefore, I think I will recommend the lognormal model with interactions
#So let's show the final model here:

glm_final_final <- glm_interactions
summary(glm_final_final)
AIC(glm_final_final)
BIC(glm_final_final)
predict_final_final <- predict(glm_final_final, newdata = test)
rmse(test$expenses, exp(predict_final_final + 0.5*summary(glm_final_final)$dispersion))

#I believe this is the best possible model given the information that we have.
#The distribution of expenses seems to be clearly lognormal; it is skewed right without a log transformation and looks normal afterwards.
#Therefore, I want to model expenses as a lognormal response if possible.
#Most models with a lognormal expense response looked questionable, but there is a clear improvement once we consider interactions between variables.
#However, the interactions do decrease the interpretability of the model a bit -- why the variables interact is unclear.
#The effects of having children on the other variables in particular do not seem to make sense a priori.
#It is also not clear why age and smokeryes have a negative effect when interacted.
#However, the residual plot analysis strongly indicated that some level of interactions was necessary.
#The smokers, in particular, seem to follow a different model from the rest.
#There are also enough non-smokers who follow a similar residual pattern that other form of interaction seems like it would be helpful.
#It is possible that there is a better way to address the residual pattern, but I believe some treatment is necessary.
#There is a separate problem that I intentionally chose a model with a slightly higher RMSE.
#I think this is defensible because the alternative was a linear response model that didn't fit the structure of the data.
#That model also had higher BIC and AIC in training, so there was strong evidence that it did not fit the structure of the data very well.
#However, it is still possible that we chose a bad model for prediction purposes thanks to the higher RMSE.
#The most important variables driving expenses seem to be smoking and age. This is likely because they create health risks (biologically).
#Both older people and smokers have higher expenses, and they have further interactions with other terms.
#BMI appears to increase the expense associated with smoking significantly. It does not appear to matter by itself.
#This is somewhat surprising to me given that high BMI can be a major health risk (like with obesity.)
#However, BMI can also be driven by genetics not associated with health risks, so this does not seem unreasonable.
#Interestingly, having more children adds to expenses at base, but it actually decreases the expenses associated with smoking and age.
#Perhaps the effects of pregnancy creates health risks for women? 
#I would think a priori the problem might be a correlation with age, but diagnostics revealed no collinearity issues in this dataset.
#Originally it seemed that having children would not be important.
#However, in the final model the effect of having five children can be approximately as large as being a smoker!
#This could be because children are included in the policy expenses, though this is unclear without more information about the dataset.

save.image()

