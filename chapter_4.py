###################
### Section 4.1 ###
###################

# Import libraries
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import pyreadr
import requests
import os

# Initial variables
y = 2
m = 50

# Estimators
pihat = y / m
pitilde = (y + 2) / (m + 4)

# Variance calculations
var1 = 1 / (4 * m)
var2 = pihat * (1 - pihat) / m
var3 = pitilde * (1 - pitilde) / m

# Critical value (z-score for 95% confidence)
z = stats.norm.ppf(0.975)

# Confidence Interval Calculations
# CI 1: Wald-type with conservative variance
ci1 = pihat + np.array([-1, 1]) * z * np.sqrt(var1)

# CI 2: Standard Wald (Normal Approximation)
ci2 = pihat + np.array([-1, 1]) * z * np.sqrt(var2)

# CI 3: Agresti-Coull style / Adjusted Wald
ci3 = pihat + np.array([-1, 1]) * z * np.sqrt(var3)

# CI 4: Clopper-Pearson (Exact Binomial)
ci4_ob = stats.binomtest(y, m).proportion_ci(confidence_level=0.95, method='exact')
ci4 = np.array([ci4_ob.low, ci4_ob.high])

# CI 5: Logit Transformation
etaci = np.log(y / (m - y)) + np.array([-1, 1]) * z * np.sqrt(1/y + 1/(m - y))
ci5 = np.exp(etaci) / (1 + np.exp(etaci))

# Create DataFrame (Transposed to match R's data.frame structure)
ci_dict = {
    "ci1": ci1,
    "ci2": ci2,
    "ci3": ci3,
    "ci4": ci4,
    "ci5": ci5
}
ci_df = pd.DataFrame(ci_dict)

print(ci_df)


###################
### Section 4.2 ###
###################

# Beetles Data
data = {
    'dose': [1.6907, 1.7242, 1.7552, 1.7842, 1.8113, 1.8369, 1.8610, 1.8839],
    'm': [59, 60, 62, 56, 63, 59, 62, 60],
    'y': [6, 13, 18, 28, 52, 53, 61, 60]
}
beetles = pd.DataFrame(data)

# Beetles Long Data
beetles_long = beetles.loc[beetles.index.repeat(beetles['m'])].copy()
y_star = []
for idx, row in beetles.iterrows():
    y_star.extend([1] * int(row['y']))          # Died
    y_star.extend([0] * int(row['m'] - row['y'])) # Survived
beetles_long['y_star'] = y_star
beetles_long = beetles_long.reset_index(drop=True)

# Creating ANOVA summary GLM function since we will use this code several times
def anova_glm(full_model, null_model):
    p_value = 1 - stats.chi2.cdf(null_model.deviance - logit1.deviance, 1)
    anova_table = pd.DataFrame({
        'Df': [None, 1],
        'Deviance': [None, null_model.deviance - full_model.deviance],
        'Resid. Df': [null_model.df_resid, full_model.df_resid],
        'Resid. Dev': [null_model.deviance, full_model.deviance], 
        'Pr(>Chi)': ["", p_value]
    }, index=['NULL', 'dose'])

    print("Analysis of Deviance Table (Type I Sequential)\n")
    print(anova_table)

    
# First Logistic Regression Model
beetles['failures'] = beetles['m'] - beetles['y']
logit1 = smf.glm(formula="y + failures ~ dose", data=beetles, family=sm.families.Binomial()).fit()
print(logit1.summary())

null_logit1 = smf.glm(formula="y + failures ~ 1", data=beetles, family=sm.families.Binomial()).fit()
anova_glm(logit1, null_logit1)

# Second Logistic Regression Model
beetles['prop_died'] = beetles['y'] / beetles['m']
logit2 = smf.glm(formula="prop_died ~ dose", data=beetles, family=sm.families.Binomial(), var_weights=beetles['m']).fit()
print(logit2.summary())

null_logit2 = smf.glm(formula="prop_died ~ 1", data=beetles, family=sm.families.Binomial(), var_weights=beetles['m']).fit()
anova_glm(logit2, null_logit2)

# Long Logistic Regression Model
logit_long = smf.glm(formula="y_star ~ dose", data=beetles_long, family=sm.families.Binomial()).fit()
print(logit_long.summary())

null_logit_long = smf.glm(formula="y_star ~ 1", data=beetles_long, family=sm.families.Binomial()).fit()
anova_glm(logit_long, null_logit_long)

# Critical Values
print(stats.chi2.ppf(0.95, [1, 6, 7, 479, 480]))


# Compare deviances
anova_glm(logit1, null_logit1)

# Probit
probit_glm = smf.glm(formula="prop_died ~ dose", data=beetles, family=sm.families.Binomial(link=sm.genmod.families.links.Probit()), var_weights=beetles['m']).fit()
print(probit_glm.summary())

null_probit_glm = smf.glm(formula="prop_died ~ 1", data=beetles, family=sm.families.Binomial(link=sm.genmod.families.links.Probit()), var_weights=beetles['m']).fit()
anova_glm(probit_glm, null_probit_glm)

# C-log-log
cloglog_glm = smf.glm(formula="prop_died ~ dose", data=beetles, family=sm.families.Binomial(link=sm.families.links.CLogLog()), var_weights=beetles['m']).fit()
print(cloglog_glm.summary())

null_cloglog = smf.glm(formula="prop_died ~ 1", data=beetles, family=sm.families.Binomial(link=sm.families.links.CLogLog()), var_weights=beetles['m']).fit()
anova_glm(cloglog_glm, null_cloglog)


# Compare residuals
# NOTE: There isn't a native python function that gets glm diagnostics automatically
# Defining function that mimics the functionality of R's "plot(<glm_object>)"
def plot_glm_diagnostics(model):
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

plot_glm_diagnostics(logit1)

plot_glm_diagnostics(probit_glm)

plot_glm_diagnostics(cloglog_glm)


# Compare Predictions / Interpretations
def get_predictions(model, new_data):
    predictions = model.get_prediction(new_data)

    # This automatically handles the back-transformation from the link scale
    frame = predictions.summary_frame(alpha=0.05)

    return pd.DataFrame({
        'dose': new_data['dose'],
        'prob': frame['mean'],
        'lower': frame['mean_ci_lower'],
        'upper': frame['mean_ci_upper']
    })

new_points = pd.DataFrame({'dose': np.linspace(beetles['dose'].min(), beetles['dose'].max(), 100)})
plot_dat = get_predictions(logit_long, new_points)

plt.figure(figsize=(8, 5))
plt.plot(plot_dat['dose'], plot_dat['prob'], color='black', label='Logit Prediction')
plt.fill_between(plot_dat['dose'], plot_dat['lower'], plot_dat['upper'], color='gray', alpha=0.5, label='95% CI')
plt.scatter(beetles['dose'], beetles['prop_died'], color='black', zorder=3, label='Observed')
plt.xlabel('Dose')
plt.ylabel('Probability of Death')
plt.title('Logit Model Predictions with 95% Confidence Band')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()


###################
### Section 4.5 ###
###################

# load crabs data from rdata url
response = requests.get('https://byu.box.com/shared/static/ok29pvry4dep5hb0wilutz0e09n8nk2i.rdata')
with open("temp_data.rdata", "wb") as f:
    f.write(response.content)
result = pyreadr.read_r("temp_data.rdata")
os.remove("temp_data.rdata")

crabs = result['crabs']
