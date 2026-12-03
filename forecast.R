# Same 3-month forecast in base R (no packages needed). Run forecast.py first.
d <- read.csv("history.csv")
H <- 3
n <- nrow(d)
growth <- function(x) c(rep(NA, H), x[(H + 1):n] / x[1:(n - H)] - 1)
lagH <- function(x) c(rep(NA, H), x[1:(n - H)])

g <- data.frame(demand = growth(d$demand), indpro = growth(d$indpro),
                chip_price = growth(d$chip_price))
train <- data.frame(target = g$demand, demand = lagH(g$demand),
                    indpro = lagH(g$indpro), chip_price = lagH(g$chip_price))
model <- lm(target ~ demand + indpro + chip_price, data = na.omit(train))
print(summary(model))

pred <- predict(model, newdata = tail(g, H))
forecast <- tail(d$demand, H) * (1 + pred)
dates <- seq(as.Date(d$date[n]), by = "month", length.out = H + 1)[-1]
print(data.frame(date = dates, forecast_demand = forecast))
