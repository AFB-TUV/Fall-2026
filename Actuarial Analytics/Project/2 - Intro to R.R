# Intro to R

# Install packages once
# Initialize packages every time you restart R

library(ggplot2)

# <- is also the assignment operator
myclass = "Actuarial Analytics"
myclass

enrollment = 20
enrollment
enrollment + 5

bool = TRUE
bool

class(myclass)
class(enrollment)
class(bool)

?length

library(dslabs)
data("murders")

numbers = 1:10
numbers

length(numbers)

select = numbers > 5
select
# functions use ()
# accessing elements uses []

numbers[select]

murders
murders[1, 2] # row column notation

colnames(murders)
rownames(murders)

murders$population # datasetname$columnname

ifelse(numbers > 5, "Big", "Small")

