# RICCARDO ANGELONI
# 0. LIBRARIES

library(quantmod)
library(R2jags)
library(ggplot2)
library(gridExtra)
library(coda)
library(rugarch)
set.seed(2026)


# 1. DATA LOADING & PREPARATION

# Downloading S&P 500 (GSPC)
getSymbols("^GSPC", src = "yahoo", from = "2020-01-01", to = "2024-01-01")
prices = Cl(GSPC)

# Log-Returns
returns = diff(log(prices))[-1]
# Centering returns
returns_centered = returns - mean(returns, na.rm=TRUE)

# Data Cleaning
model_df <- data.frame(
  Date = index(returns_centered),
  Returns = as.numeric(returns_centered)
)
model_df <- na.omit(model_df)
N <- nrow(model_df)


# 2. DESCRIPTIVE ANALYSIS

# A. Returns Plot
plot1 <- ggplot(model_df, aes(x=Date, y=Returns)) +
  geom_line(col="grey30", size=0.5) +
  theme_classic() +
  labs(title="S&P 500 Returns")

# B. Squared Returns
plot2 <- ggplot(model_df, aes(x=Date, y=Returns^2)) +
  geom_line(col="darkred", alpha=0.7) +
  theme_classic() +
  labs(title="Squared Returns")

grid.arrange(plot1, plot2, nrow=2)


# 3. PARAMETER RECOVERY CHECK

# Simulate synthetic data from a known SV process with constant volatility
true_sigma_const <- 0.015
sim_data_const <- rnorm(500, mean = 0, sd = true_sigma_const)

# JAGS Simulation Model
cat("model {
  sigma ~ dunif(0, 5)
  tau <- pow(sigma, -2)
  for(t in 1:N) { y[t] ~ dnorm(0, tau) }
}", file="sim_model_const.txt")

# Run Recovery
fit_rec_const <- jags(data=list(y=sim_data_const, N=500), 
                      parameters.to.save=c("sigma"), 
                      model.file="sim_model_const.txt", n.chains=3, n.iter=5000)

# Check
print(fit_rec_const$BUGSoutput$summary["sigma", c("mean","2.5%","97.5%", "Rhat")])

# Simulate synthetic data from a known SV Normal process
simulate_sv <- function(n_sim, mu, phi, sigma) {
  h <- numeric(n_sim)
  y <- numeric(n_sim)
  h[1] <- rnorm(1, mu, sigma/sqrt(1-phi^2))
  y[1] <- rnorm(1, 0, exp(h[1]/2))
  for(t in 2:n_sim) {
    h[t] <- rnorm(1, mu + phi*(h[t-1]-mu), sigma)
    y[t] <- rnorm(1, 0, exp(h[t]/2))
  }
  return(list(y=y, h=h))
}

# True parameters
true_params <- list(mu = -9, phi = 0.95, sigma = 0.2)
sim_data <- simulate_sv(500, true_params$mu, true_params$phi, true_params$sigma)

# JAGS Simulation Model
cat("model {
  mu ~ dnorm(0, 0.1)
  phi ~ dunif(-1, 1)
  sigma ~ dunif(0, 2)
  tau_h <- pow(sigma, -2)
  h[1] ~ dnorm(mu, tau_h*(1-phi*phi))
  for(t in 2:N) { h[t] ~ dnorm(mu + phi*(h[t-1]-mu), tau_h) }
  for(t in 1:N) { y[t] ~ dnorm(0, exp(-h[t])) }
}", file="sim_model.txt")

# Run Recovery
fit_rec <- jags(data=list(y=sim_data$y, N=500), 
                parameters.to.save=c("mu","phi","sigma"), 
                model.file="sim_model.txt", n.chains=3, n.iter=5000)

# Check
print(fit_rec$BUGSoutput$summary[c("mu","phi","sigma"), c("mean","2.5%","97.5%", "Rhat")])

# Simulate synthetic data from a known SV t-Student process
simulate_sv_t <- function(n_sim, mu, phi, sigma, nu) {
  h <- numeric(n_sim)
  y <- numeric(n_sim)
  h[1] <- rnorm(1, mu, sigma/sqrt(1-phi^2))
  y[1] <- rt(1, df=nu) * exp(h[1]/2)
  for(t in 2:n_sim) {
    h[t] <- rnorm(1, mu + phi*(h[t-1]-mu), sigma)
    y[t] <- rt(1, df=nu) * exp(h[t]/2)
  }
  return(list(y=y, h=h))
}

# True parameters
true_params_t <- list(mu = -9, phi = 0.95, sigma = 0.2, nu = 7)
sim_data_t <- simulate_sv_t(1000, true_params_t$mu, true_params_t$phi, true_params_t$sigma, true_params_t$nu)

# JAGS Simulation Model
cat("model {
  mu ~ dnorm(0, 0.1)
  phi ~ dunif(-1, 1)
  sigma ~ dunif(0, 5)
  nu ~ dunif(2, 100)
  tau_h <- pow(sigma, -2)
  h[1] ~ dnorm(mu, tau_h*(1-phi*phi))
  for(t in 2:N) { h[t] ~ dnorm(mu + phi*(h[t-1]-mu), tau_h) }
  for(t in 1:N) { y[t] ~ dt(0, exp(-h[t]), nu) }
}", file="sim_model_t.txt")

# Run Recovery
fit_rec_t <- jags(data=list(y=sim_data_t$y, N=1000), 
                  parameters.to.save=c("mu","phi","sigma","nu"), 
                  model.file="sim_model_t.txt", n.chains=3, n.iter=7000)

# Check
print(fit_rec_t$BUGSoutput$summary[c("mu","phi","sigma","nu"), c("mean","2.5%","97.5%","Rhat")])

# Simulate synthetic data from a known SV Random Walk process
simulate_sv_rw <- function(n_sim, sigma_eta, nu) {
  h <- numeric(n_sim)
  y <- numeric(n_sim)
  h[1] <- rnorm(1, mean = -9, sd = sigma_eta) #near 0 to avoid explosion
  y[1] <- rt(1, df=nu) * exp(h[1]/2)
  for(t in 2:n_sim) {
    h[t] <- rnorm(1, mean = h[t-1], sd = sigma_eta)
    y[t] <- rt(1, df=nu) * exp(h[t]/2)
  }
  return(list(y=y, h=h))
}

# True parameters
true_params_rw <- list(sigma_eta = 0.1, nu=7)
sim_data_rw <- simulate_sv_rw(1000, true_params_rw$sigma_eta, true_params_rw$nu)

# JAGS Simulation Model
cat("model {
  sigma_eta ~ dunif(0, 5)
  tau_eta <- pow(sigma_eta, -2)
  nu ~ dunif(2,100)
  h[1] ~ dnorm(-9, 0.1) 
  for(t in 2:N) { h[t] ~ dnorm(h[t-1], tau_eta) }
  for(t in 1:N) { y[t] ~ dt(0, exp(-h[t]), nu) }
}", file="sim_model_rw.txt")

# Run Recovery
fit_rec_rw <- jags(data=list(y=sim_data_rw$y, N=1000), 
                   parameters.to.save=c("sigma_eta", "nu"), 
                   model.file="sim_model_rw.txt", n.chains=3, n.iter=50000, n.burnin=10000, n.thin=40)

# Check
print(fit_rec_rw$BUGSoutput$summary[c("sigma_eta", "nu"), c("mean","2.5%","97.5%", "Rhat")])


# 4. BAYESIAN MODELS DEFINITION

jags_data <- list(y=model_df$Returns, N=N)
inits_fn <- function() list(mu=-9, phi=0.9, sigma=0.2)
inits_rw <- function() list(sigma_eta=0.2, nu=7)

# MODEL A: Constant Volatility
cat("model {
  sigma ~ dunif(0, 5)
  tau <- pow(sigma, -2)
  for(t in 1:N) { y[t] ~ dnorm(0, tau) }
}", file="model_const.txt")

# MODEL B: Stochastic Volatility Normal
cat("model {
  mu ~ dnorm(0, 0.1)
  phi ~ dunif(-1, 1)
  sigma ~ dunif(0, 5)
  tau_h <- pow(sigma, -2)
  h[1] ~ dnorm(mu, tau_h*(1-phi*phi))
  for(t in 2:N) { h[t] ~ dnorm(mu + phi*(h[t-1]-mu), tau_h) }
  for(t in 1:N) { y[t] ~ dnorm(0, exp(-h[t])) }
}", file="model_sv_norm.txt")

# MODEL C: Stochastic Volatility (t-Student)
cat("model {
  mu ~ dnorm(0, 0.1)
  phi ~ dunif(-1, 1)
  sigma ~ dunif(0, 5)
  nu ~ dunif(2, 100)
  tau_h <- pow(sigma, -2)
  h[1] ~ dnorm(mu, tau_h*(1-phi*phi))
  for(t in 2:N) { h[t] ~ dnorm(mu + phi*(h[t-1]-mu), tau_h) }
  for(t in 1:N) { y[t] ~ dt(0, exp(-h[t]), nu) }
}", file="model_sv_t.txt")

# MODEL D: Random Walk SV
cat("model {
  sigma_eta ~ dunif(0, 5)
  tau_eta <- pow(sigma_eta, -2)
  nu ~ dunif(2, 100)
  h[1] ~ dnorm(0, 0.1)
  for(t in 2:N) { h[t] ~ dnorm(h[t-1], tau_eta) }
  for(t in 1:N) { y[t] ~ dt(0, exp(-h[t]), nu) }
}", file="model_sv_rw.txt")

# 5. MCMC ESTIMATION & DIAGNOSTICS

# MCMC Parameters
n_iter <- 100000
n_burnin <- 20000
n_thin <- 50

# A. Run Constant Volatility Model
fit_const <- jags(data=jags_data, parameters.to.save=c("sigma"), 
                  model.file="model_const.txt", n.chains=3, n.iter=n_iter-95000) #less iterations since it converges earlier

# B. Run SV Normal Model
fit_sv_norm <- jags(data=jags_data, 
                    parameters.to.save=c("mu","phi","sigma","h"), 
                    inits=inits_fn, 
                    model.file="model_sv_norm.txt", 
                    n.chains=3, n.iter=n_iter, n.burnin=n_burnin, n.thin=n_thin)

# C. Run SV T-student Model
fit_sv_t <- jags(data=jags_data, 
                 parameters.to.save=c("mu","phi","sigma","nu","h"), 
                 inits=inits_fn, 
                 model.file="model_sv_t.txt", 
                 n.chains=3, n.iter=n_iter, n.burnin=n_burnin, n.thin=n_thin)

# D. Run SV Random Walk Model
fit_sv_rw <- jags(data=jags_data, 
                  parameters.to.save=c("sigma_eta", "nu", "h"), 
                  inits=inits_rw, 
                  model.file="model_sv_rw.txt", 
                  n.chains=3, n.iter=n_iter+40000, n.burnin=n_burnin+40000, n.thin=n_thin) #more iterations since it converges further


# Diagnostics
# A. Constant Volatility Model
mcmc_const <- as.mcmc(fit_const)
print(gelman.diag(mcmc_const[,"sigma"]))
traceplot(mcmc_const[,"sigma"], main="Traceplot Sigma", smooth = FALSE)
acf(mcmc_const[,"sigma"][[1]], main="ACF Sigma")

# B. SV Normal Model
mcmc_norm <- as.mcmc(fit_sv_norm)
print(gelman.diag(mcmc_norm[,c("mu","phi","sigma")]))
traceplot(mcmc_norm[,"phi"], main="Traceplot Phi (SV-Normal)", smooth = FALSE)
acf(mcmc_norm[,"phi"][[1]], main="ACF Phi (SV-Normal)")
traceplot(mcmc_norm[,"sigma"], main="Traceplot Sigma (SV-Normal)", smooth = FALSE)
acf(mcmc_norm[,"sigma"][[1]], main="ACF Sigma (SV-Normal)")
traceplot(mcmc_norm[,"mu"], main="Traceplot Mu (SV-Normal)", smooth = FALSE)
acf(mcmc_norm[,"mu"][[1]], main="ACF Mu (SV-Normal)")

# C. SV t-Student Model
mcmc_t <- as.mcmc(fit_sv_t)
print(gelman.diag(mcmc_t[,c("mu","phi","sigma","nu")]))
traceplot(mcmc_t[,"phi"], main="Traceplot Phi (SV-t)", smooth = FALSE)
acf(mcmc_t[,"phi"][[1]], main="ACF Phi (SV-t)")
traceplot(mcmc_t[,"sigma"], main="Traceplot Sigma (SV-t)", smooth = FALSE)
acf(mcmc_t[,"sigma"][[1]], main="ACF Sigma (SV-t)")
traceplot(mcmc_t[,"nu"], main="Traceplot Nu (SV-t)", smooth = FALSE)
acf(mcmc_t[,"nu"][[1]], main="ACF Nu (SV-t)")
traceplot(mcmc_t[,"mu"], main="Traceplot Mu (SV-t)", smooth = FALSE)
acf(mcmc_t[,"mu"][[1]], main="ACF Mu (SV-t)")

# D. SV Random Walk Model  
mcmc_rw <- as.mcmc(fit_sv_rw)
print(gelman.diag(mcmc_rw[,c("sigma_eta", "nu")]))
traceplot(mcmc_rw[,"sigma_eta"], main="Traceplot Sigma_eta (SV-RW)", smooth = FALSE)
acf(mcmc_rw[,"sigma_eta"][[1]], main="ACF Sigma_eta (SV-RW)")
traceplot(mcmc_rw[,"nu"], main="Traceplot Nu (SV-RW)", smooth = FALSE)
acf(mcmc_rw[,"nu"][[1]], main="ACF Nu (SV-RW)")

# Posterior Estimates
fit_sv_norm$BUGSoutput$summary[c("mu", "phi", "sigma"), c("mean", "sd")]
fit_sv_t$BUGSoutput$summary[c("mu", "phi", "sigma", "nu"), c("mean", "sd")]
fit_sv_rw$BUGSoutput$summary[c("sigma_eta", "nu"), c("mean", "sd")]  
fit_const$BUGSoutput$summary["sigma", c("mean", "sd")]

# 6. MODEL COMPARISON: DIC

dic_res <- data.frame(
  Model = c("Constant Vol", "SV Normal", "SV t-Student", "SV Random Walk"),
  DIC   = c(fit_const$BUGSoutput$DIC, 
            fit_sv_norm$BUGSoutput$DIC, 
            fit_sv_t$BUGSoutput$DIC,
            fit_sv_rw$BUGSoutput$DIC)
)
print(dic_res) 


# 7. FREQUENTIST COMPARISON: GARCH 

# Specify GARCH(1,1) with t-Student errors
spec_garch <- ugarchspec(
  variance.model = list(model = "sGARCH", garchOrder = c(1, 1)),
  mean.model = list(armaOrder = c(0, 0), include.mean = FALSE),
  distribution.model = "std"
)

# Fit GARCH using Maximum Likelihood
fit_garch <- ugarchfit(spec = spec_garch, data = model_df$Returns)
print(coef(fit_garch))

# Extract Conditional Volatility (Sigma_t)
vol_garch <- sigma(fit_garch)


# 8. FINAL COMPARATIVE PLOT

# SV T-stud vs Garch
# Extract Bayesian Volatility from the Log_Volatility
summ_sv1 <- fit_sv_t$BUGSoutput$summary
vol_bayes_mean1 <- exp(summ_sv1[2:(nrow(summ_sv1)-4), "mean"] / 2)
vol_bayes_low1  <- exp(summ_sv1[2:(nrow(summ_sv1)-4), "2.5%"] / 2)
vol_bayes_high1 <- exp(summ_sv1[2:(nrow(summ_sv1)-4), "97.5%"] / 2)

# Create Plot Dataframe
plot_data1 <- data.frame(
  Date = model_df$Date,
  Returns = model_df$Returns,
  Vol_Bayes = vol_bayes_mean1,
  Vol_Bayes_L = vol_bayes_low1,
  Vol_Bayes_H = vol_bayes_high1,
  Vol_Freq_GARCH = as.numeric(vol_garch)
)

# Visualization
plot3 <- ggplot(plot_data1, aes(x=Date)) +
  # 1. Real Returns (Background)
  geom_segment(aes(xend=Date, y=0, yend=Returns), col="grey90") +
  
  # 2. Bayesian Credible Interval
  geom_ribbon(aes(ymin=Vol_Bayes_L, ymax=Vol_Bayes_H, fill="Bayesian 95% CI"), alpha=0.3) +
  
  # 3. Bayesian Mean Estimate (Red Line)
  geom_line(aes(y=Vol_Bayes, color="Bayesian SV (t-Stud)"), size=0.8) +
  
  # 4. Frequentist GARCH Estimate (Blue Dashed Line)
  geom_line(aes(y=Vol_Freq_GARCH, color="Frequentist GARCH"), linetype="dashed", size=0.6) +
  
  scale_color_manual(name="Model", values=c("Bayesian SV (t-Stud)"="firebrick", "Frequentist GARCH"="navy")) +
  scale_fill_manual(name="Uncertainty", values=c("Bayesian 95% CI"="firebrick")) +
  
  labs(title="Model Comparison: Bayesian SV t-Stud vs Frequentist GARCH",
       y="Volatility (Sigma)", x="Date") +
  theme_classic() +
  theme(legend.position="bottom")

print(plot3)

# SV Random Walk vs Garch
# Extract Bayesian Volatility from the Log_Volatility
summ_sv2 <- fit_sv_rw$BUGSoutput$summary
vol_bayes_mean2 <- exp(summ_sv2[2:(nrow(summ_sv2)-2), "mean"] / 2)
vol_bayes_low2  <- exp(summ_sv2[2:(nrow(summ_sv2)-2), "2.5%"] / 2)
vol_bayes_high2 <- exp(summ_sv2[2:(nrow(summ_sv2)-2), "97.5%"] / 2)

# Create Plot Dataframe
plot_data2 <- data.frame(
  Date = model_df$Date,
  Returns = model_df$Returns,
  Vol_Bayes = vol_bayes_mean2,
  Vol_Bayes_L = vol_bayes_low2,
  Vol_Bayes_H = vol_bayes_high2,
  Vol_Freq_GARCH = as.numeric(vol_garch)
)

# Visualization
plot4 <- ggplot(plot_data2, aes(x=Date)) +
  # Real Returns in the background (Grey)
  geom_segment(aes(xend=Date, y=0, yend=Returns), col="grey90", alpha=0.7) +
  
  # Bayesian Credible Interval (95%)
  geom_ribbon(aes(ymin=Vol_Bayes_L, ymax=Vol_Bayes_H, fill="Bayesian 95% CI"), alpha=0.3) +
  
  # Bayesian Random Walk Mean Estimate (Firebrick Red)
  geom_line(aes(y=Vol_Bayes, color="Bayesian SV (RW)"), size=0.8) +
  
  # Frequentist GARCH benchmark (Navy Blue)
  geom_line(aes(y=Vol_Freq_GARCH, color="Frequentist GARCH"), linetype="dashed", size=0.6) +
  
  # Custom Colors and Labels
  scale_color_manual(name="Model", values=c("Bayesian SV (RW)"="firebrick", "Frequentist GARCH"="navy")) +
  scale_fill_manual(name="Uncertainty", values=c("Bayesian 95% CI"="firebrick")) +
  
  labs(title="Model Comparison: Bayesian SV RW vs Frequentist GARCH",
       y="Volatility (Sigma)", x="Date") +
  theme_classic() +
  theme(legend.position="bottom")

print(plot4)


# 9. OUT-OF-SAMPLE FORECASTING

# Temporal split definition 
split_date <- as.Date("2023-06-01")
split_idx <- which(model_df$Date >= split_date)[1]

# Proxy Volatility (Absolute Returns)
proxy_vol_real <- abs(model_df$Returns[split_idx:N])

# SV t-Student 
# Creating the Y vector with NA for the last semester
y_oos_1 <- model_df$Returns
y_oos_1[split_idx:N] <- NA

# Data
jags_data_oos_1 <- list(y = y_oos_1, N = N)

# Model Execution 
fit_oos_1 <- jags(data=jags_data_oos_1, 
                  parameters.to.save=c("h"), inits=inits_fn,
                  model.file="model_sv_t.txt",  
                  n.chains=3, n.iter=n_iter, n.burnin=n_burnin, n.thin=n_thin)

# Extraction and Transformation
h_samples_oos_1 <- fit_oos_1$BUGSoutput$sims.list$h
h_forecast_1 <- h_samples_oos_1[, split_idx:N]

vol_forecast_samples_1 <- exp(h_forecast_1 / 2)

vol_forecast_mean_1 <- apply(vol_forecast_samples_1, 2, mean)
vol_forecast_median_1 <- apply(vol_forecast_samples_1, 2, median)
vol_forecast_low_1 <- apply(vol_forecast_samples_1, 2, quantile, probs = 0.025)
vol_forecast_high_1 <- apply(vol_forecast_samples_1, 2, quantile, probs = 0.975)

# RMSE
rmse_oos_mean_1 <- sqrt(mean((proxy_vol_real - vol_forecast_mean_1)^2))
rmse_oos_med_1 <- sqrt(mean((proxy_vol_real - vol_forecast_median_1)^2))

# Plot
df_oos_plot_1 <- data.frame(
  Date = model_df$Date[split_idx:N],
  Real_Abs_Ret = proxy_vol_real,
  Forecast_Vol_med_1 = vol_forecast_median_1,
  Forecast_Vol_mean_1 = vol_forecast_mean_1,
  Lower_1 = vol_forecast_low_1,
  Upper_1 = vol_forecast_high_1
)

plot5 <- ggplot(df_oos_plot_1, aes(x=Date)) +
  geom_line(aes(y=Real_Abs_Ret, color="Absolute Returns"), alpha=0.6, size=0.6) +
  geom_ribbon(aes(ymin=Lower_1, ymax=Upper_1), fill="darkblue", alpha=0.2) +
  geom_line(aes(y=Forecast_Vol_med_1, color="Median Forecast Volatility"), size=1) +
  geom_line(aes(y=Forecast_Vol_mean_1, color="Mean Forecast Volatility"), size=1) +
  scale_color_manual(name="", 
                     values=c("Absolute Returns"="firebrick", 
                              "Median Forecast Volatility"="darkblue",
                              "Mean Forecast Volatility"="lightgreen")) +
  labs(title="Out-of-Sample Forecast: t-Student Volatility vs Reality",
       subtitle=paste("From", split_date, "to 2024-01-01"),
       y="Volatility / |Returns|", x="Date") +
  theme_classic() +
  theme(legend.position="bottom", plot.title = element_text(face="bold"))

print(plot5)

# SV Random Walk
# Creating the Y vector with NA for the last semester
y_oos_2 <- model_df$Returns
y_oos_2[split_idx:N] <- NA

# Data
jags_data_oos_2 <- list(y = y_oos_2, N = N)

# Model Execution 
fit_oos_2 <- jags(data=jags_data_oos_2, 
                  parameters.to.save=c("h"), 
                  inits=inits_rw,                 
                  model.file="model_sv_rw.txt",  
                  n.chains=3, n.iter=n_iter+40000, n.burnin=n_burnin+40000, n.thin=n_thin)

# Extraction and Transformation
h_samples_oos_2 <- fit_oos_2$BUGSoutput$sims.list$h
h_forecast_2 <- h_samples_oos_2[, split_idx:N]

vol_forecast_samples_2 <- exp(h_forecast_2 / 2)

vol_forecast_mean_2 <- apply(vol_forecast_samples_2, 2, mean)
vol_forecast_median_2 <- apply(vol_forecast_samples_2, 2, median)
vol_forecast_low_2 <- apply(vol_forecast_samples_2, 2, quantile, probs = 0.025)
vol_forecast_high_2 <- apply(vol_forecast_samples_2, 2, quantile, probs = 0.975)

# RMSE
rmse_oos_mean_2 <- sqrt(mean((proxy_vol_real - vol_forecast_mean_2)^2))
rmse_oos_med_2 <- sqrt(mean((proxy_vol_real - vol_forecast_median_2)^2))

# Plot
df_oos_plot_2 <- data.frame(
  Date = model_df$Date[split_idx:N],
  Real_Abs_Ret = proxy_vol_real,
  Forecast_Vol_med_2 = vol_forecast_median_2,
  Forecast_Vol_mean_2 = vol_forecast_mean_2,
  Lower_2 = vol_forecast_low_2,
  Upper_2 = vol_forecast_high_2
)

plot6 <- ggplot(df_oos_plot_2, aes(x=Date)) +
  geom_line(aes(y=Real_Abs_Ret, color="Absolute Returns"), alpha=0.6, size=0.6) +
  geom_ribbon(aes(ymin=Lower_2, ymax=Upper_2), fill="darkblue", alpha=0.2) +
  geom_line(aes(y=Forecast_Vol_med_2, color="Median Forecast Volatility"), size=1) +
  geom_line(aes(y=Forecast_Vol_mean_2, color="Mean Forecast Volatility"), size=1) +
  scale_color_manual(name="", 
                     values=c("Absolute Returns"="firebrick", 
                              "Median Forecast Volatility"="darkblue",
                              "Mean Forecast Volatility"="lightgreen")) +
  coord_cartesian(ylim = c(-0, 0.04)) +
  labs(title="Out-of-Sample Forecast: Random Walk Volatility vs Reality",
       subtitle=paste("From", split_date, "to 2024-01-01"),
       y="Volatility / |Returns|", x="Date") +
  theme_classic() +
  theme(legend.position="bottom", plot.title = element_text(face="bold"))

print(plot6)
