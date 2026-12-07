# Multiple Linear Regression R Demo


library(ISLR)
library(broom)
data("Carseats")
summary(Carseats)

mlr = lm(Sales ~ ., data = Carseats)
summary(mlr)
confint(mlr, level = 0.95)

mlr2 = lm(Sales ~ CompPrice + Income + Advertising + Price + ShelveLoc + Age, data = Carseats)
summary(mlr2)

glance(mlr2) # model level
tidy(mlr2) # summary coeff
augment(mlr2) # obs level data

# what hurts Sales? bad shelf loc, price (higher is worse), age (higher is worse)
?Carseats

# transformation illustration
mlr3 = lm(Sales ~ CompPrice + Income + sqrt(Advertising) + Price + ShelveLoc + Age, data = Carseats)
summary(mlr3)

# interactions
mlr4 = lm(Sales ~ CompPrice + Income + sqrt(Advertising) + Price + ShelveLoc + Age + Price:Age, data = Carseats)
summary(mlr4)

mlr4a = lm(Sales ~ CompPrice + Income + sqrt(Advertising) + ShelveLoc + Price*Age, data = Carseats)
summary(mlr4a)
# * ensures main effects included w/interaction

mlr5 = lm(Sales ~ CompPrice * Income * sqrt(Advertising) * Price * ShelveLoc * Age, data = Carseats)
summary(mlr5) # possible overfit?

mlrinteract = lm(Sales ~ CompPrice + Income + sqrt(Advertising) + Price + ShelveLoc + Age + CompPrice:Income, data = Carseats)
summary(mlrinteract)

# F-test
ftest = anova(mlr2, mlr)
ftest
# fail to reject H0, more complex not signf. better

