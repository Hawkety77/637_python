###################
### Section 3.2 ###
###################

# Import libraries
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo # used to load dataset

# Load dataset
orings = fetch_ucirepo(id=92).data.original.sort_values(by = 'launch_temp').reset_index(drop=True)

# Prepare X matrix
temp = orings['launch_temp']
X = np.column_stack((np.ones(len(temp)), temp))

# Prepare y vector (1 if the o-ring failed else 0)
y = np.where(orings['num_thermal_distress'] > 0, 1, 0) 

# Starting Values for IWLS
b0 = 0
b1 = 0
epsilon = 0.00001
diff = 1
iter_count = 0

b = np.array([0, 0])

# IWLS Loop
while diff > epsilon:
    
    ### W and z in terms of beta only (not g'(mu), etc.) ###
    # W = np.diag(np.exp(X @ b) / (1 + np.exp(X @ b))**2)
    # z = (X @ b) + (y - np.exp(X @ b)/(1 + np.exp(X @ b))) * (1 + np.exp(X @ b))**2 / np.exp(X @ b)

    ### W and z as general as possible ###
    mui = np.exp(X @ b) / (1 + np.exp(X @ b))
    varyi = mui * (1 - mui)
    gprimemui = 1 / (mui * (1 - mui))
    z = X @ b + (y - mui) * gprimemui
    W = np.diag(1 / (varyi * gprimemui**2))

    b_new = np.linalg.inv(X.T @ W @ X) @ X.T @ W @ z
    diff = np.sum((b_new - b)**2)
    
    b = b_new.copy()
    iter_count += 1
    print(f"Iteration: {iter_count}")
    print(f"Estimate: (Intercept, Temp)\n{b}\n")

# Compare to the fitted values from the GLM
data = pd.DataFrame({'y': y, 
                    'temp': temp})
model = smf.glm(formula='y ~ temp', data=data, family=sm.families.Binomial()).fit() # This is the direct equivalent to R's "glm(y ~ temp, family=binomial)"
print(model.params)

print(model.fit_history['iteration'])

###################
### Section 3.4 ###
###################

modA = smf.glm(formula='y ~ temp', data=data).fit()
print(modA.params)

modB = smf.glm(formula='y ~ temp', data=data, family=sm.families.Poisson()).fit()
print(modB.params)
print(f"\nModel B Iterations: {modB.fit_history['iteration']}")

###################
### Section 3.5 ###
###################

print(model.summary())

#####################
### Section 3.6.1 ###
#####################

# Simple model
model_simple = smf.glm(formula='y ~ 1', data=data, family=sm.families.Binomial()).fit()
b0 = model_simple.params['Intercept']
phat = np.repeat(np.exp(b0) / (1 + np.exp(b0)), len(data))
D = -2 * (np.sum(y * np.log(phat) + (1 - y) * np.log(1 - phat)))
print(D)

critical_value = stats.chi2.ppf(0.95, len(temp) - 1)
print(critical_value)

p_val = stats.chi2.cdf(D, len(temp) - 1)
print(p_val)


# Model with temperature
model_temp = smf.glm(formula='y ~ temp', data=data, family=sm.families.Binomial()).fit()
b = np.array(model_temp.params)
phat = np.exp(X @ b) / (1 + np.exp(X @ b))
D = -2 * (np.sum(y * np.log(phat) + (1 - y) * np.log(1 - phat)))
print(D)

critical_value = stats.chi2.ppf(0.95, len(temp) - 2)
print(critical_value)

p_val = stats.chi2.cdf(D, len(temp) - 2)
print(p_val)


print(model_simple.summary())

print(model_temp.summary())

#####################
### Section 3.6.2 ###
#####################

print(stats.chi2.ppf(0.95, 2-1))

print(stats.chi2.cdf(7.952, 2-1))


# NOTE: The resulting values will differ slightly from R due to RNG
np.random.seed(77)
x = np.random.normal(size=len(data))
data['x'] = x
model_x = smf.glm(formula='y ~ x', data=data, family=sm.families.Binomial()).fit()
b = np.array(model_x.params)
phat = np.exp(b[0] + b[1] * x) / (1 + np.exp(b[0] + b[1] * x))
D = -2 * (np.sum(y * np.log(phat) + (1 - y) * np.log(1 - phat)))
print(D)

print(stats.chi2.ppf(0.95, len(x) - 2))

print(stats.chi2.cdf(D, len(x) - 2))

print(stats.chi2.cdf(0.42, 1))

#####################
### Section 3.6.4 ###
#####################

preds_final = pd.DataFrame({
    'muhat': model.get_prediction(linear=False).predicted,
    'muhat2': model.predict(data),
    'etahat': model.get_prediction(linear=True).predicted,
    'temp': (temp - np.mean(temp)) * model.params['temp']
})

print(preds_final.head(3))

coefterms_se = np.abs(temp - np.mean(temp)) * model.bse['temp']
preds_se_final = pd.DataFrame({
    'muhat_se': model.get_prediction(linear=False).se,
    'etahat_se': model.get_prediction(linear=True).se,
    'temp': np.abs(temp - np.mean(temp)) * model.bse['temp']
})

print(preds_se_final.head(3))

#####################
### Section 3.6.5 ###
#####################

muhat = model.predict()
response_residuals = y - muhat

plt.figure(figsize=(8, 5))
plt.scatter(muhat, response_residuals, alpha=0.6)
plt.axhline(0, color='gray', linestyle='--', linewidth=1.5)
plt.xlabel("Fitted (muhat)")
plt.ylabel("y - muhat")
plt.title("'Residuals' vs. Fitted")
plt.ylim(-1, 1)
plt.xlim(0, 1)
plt.show()


pearson = pd.DataFrame({
    'glmresid': model.resid_pearson,
    'byhandresid': (y - muhat) / np.sqrt(muhat * (1 - muhat))
})
print("Pearson Residuals:")
print(pearson.head(3))


ll_sat = stats.binom.logpmf(y, 1, y)
ll_mod = stats.binom.logpmf(y, 1, muhat)
diplus = np.sqrt(2 * (ll_sat - ll_mod))

deviance = pd.DataFrame({
    'glmresid': model.resid_deviance,
    'byhandresid': np.sign(y - muhat) * diplus
})
print(deviance.head(3))


g_prime_muhat = 1 / (muhat * (1 - muhat))

working = pd.DataFrame({
    'glmresid': model.resid_working,
    'byhandresid': (y - muhat) * g_prime_muhat
})

print("\nWorking Residuals:")
print(working.head(3))

################
### Plotting ###
################

# NOTE: There isn't a "one and done" function for glm diagnostics in python, 
# each one needs to be calculated individually as shown below

# Set up a 2x2 grid
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.subplots_adjust(hspace=0.3, wspace=0.3)

# 1. Residuals vs Fitted
axes[0, 0].scatter(model.predict(), 
                    model.resid_deviance, 
                    alpha=0.5, 
                    facecolors='none', 
                    edgecolors='b')
axes[0, 0].axhline(0, color='grey', linestyle='--', lw=1)
axes[0, 0].set_title('Residuals vs Fitted')
axes[0, 0].set_xlabel('Predicted values')
axes[0, 0].set_ylabel('Deviance Residuals')

# 2. Normal Q-Q
sm.qqplot(model.resid_deviance, 
            line='45', 
            ax=axes[0, 1])
axes[0, 1].get_lines()[-1].set_color('grey')
axes[0, 1].set_title('Normal Q-Q')

# 3. Scale-Location
axes[1, 0].scatter(model.predict(), 
                    np.sqrt(np.abs(model.get_influence().resid_studentized)), 
                    alpha=0.5, 
                    facecolors='none', 
                    edgecolors='b')
axes[1, 0].set_title('Scale-Location')
axes[1, 0].set_xlabel('Predicted values')
axes[1, 0].set_ylabel(r'$\sqrt{|Standardized\ Residuals|}$')

# 4. Residuals vs Leverage
axes[1, 1].scatter(model.get_influence().hat_matrix_diag, 
                    model.get_influence().resid_studentized, 
                    alpha=0.5, 
                    facecolors='none', 
                    edgecolors='b')
axes[1, 1].axhline(0, color='grey', linestyle='--', lw=1)
axes[1, 1].set_title('Residuals vs Leverage')
axes[1, 1].set_xlabel('Leverage')
axes[1, 1].set_ylabel('Standardized Residuals')

plt.show()

###################
### Other plots ###
###################

# Set up a 1x2 grid
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 1. Cook's Distance Plot
axes[0].stem(np.arange(len(model.get_influence().cooks_distance[0])), 
                model.get_influence().cooks_distance[0], 
                markerfmt=",", 
                basefmt = "grey")
axes[0].set_title("Cook's distance")
axes[0].set_xlabel("Obs. number")
axes[0].set_ylabel("Cook's distance")

# 2. Index Plot 
axes[1].scatter(np.arange(len(model.get_influence().cooks_distance[0])), 
                model.get_influence().cooks_distance[0], 
                facecolors='none', 
                edgecolors='b')
axes[1].axhline(0, color='grey', linestyle='--', lw=1)
axes[1].set_title("Cook's distance (Index Plot)")
axes[1].set_xlabel("Index")
axes[1].set_ylabel("Cook's distance")

plt.tight_layout()
plt.show()