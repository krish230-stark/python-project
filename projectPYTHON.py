import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


plt.style.use('dark_background')

plt.rcParams.update({
    'figure.facecolor': '#0d1117',
    'axes.facecolor':   '#161b22',
    'axes.edgecolor':   '#30363d',
    'axes.labelcolor':  '#e6edf3',
    'xtick.color':      '#8b949e',
    'ytick.color':      '#8b949e',
    'text.color':       '#e6edf3',
    'grid.color':       '#21262d'
})


#  LOAD DATA
df = pd.read_csv(r'C:\Users\Lenovo\Downloads\Meteorite_Landings.csv')
df.columns = df.columns.str.strip()

df = df.dropna(subset=['mass (g)', 'year', 'reclat', 'reclong'])
df = df[df['mass (g)'] > 0]
df = df[(df['year'] >= 1800) & (df['year'] <= 2023)]
df['log_mass'] = np.log10(df['mass (g)'])

#
#  PLOT 1: DECADE COUNT

plt.figure()
df['decade'] = (df['year'] // 10) * 10
df['decade'].value_counts().sort_index().plot(kind='bar', color='#58a6ff')
plt.title("Meteorite Discoveries per Decade", fontsize=14, fontweight='bold')
plt.grid(alpha=0.2)
plt.show()


#  PLOT 2: MASS DISTRIBUTION

plt.figure()
sns.histplot(df['log_mass'], kde=True, color='#f78166')
plt.title("Mass Distribution (log scale)", fontsize=14, fontweight='bold')
plt.grid(alpha=0.2)
plt.show()


#  PLOT 3: FALL VS FOUND

plt.figure()
df['fall'].value_counts().plot.pie(
    autopct='%1.1f%%',
    colors=['#58a6ff', '#f78166']
)
plt.title("Fall vs Found", fontsize=14, fontweight='bold')
plt.ylabel('')
plt.show()

#  PLOT 4: TOP CLASSES

plt.figure()
df['recclass'].value_counts().head(10).plot.barh(color='#3fb950')
plt.title("Top 10 Meteorite Classes", fontsize=14, fontweight='bold')
plt.grid(alpha=0.2)
plt.show()

#  PLOT 5: YEAR VS MASS

plt.figure()
sample = df.sample(min(5000, len(df)))
plt.scatter(sample['year'], sample['log_mass'], alpha=0.3, color='#d2a8ff')
plt.title("Year vs Mass", fontsize=14, fontweight='bold')
plt.grid(alpha=0.2)
plt.show()


# PLOT 6: CORRELATION

plt.figure()
sns.heatmap(df[['mass (g)','year','reclat','reclong']].corr(),
            annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap", fontsize=14, fontweight='bold')
plt.show()

# PLOT 7: BOXPLOT

plt.figure()
sns.boxplot(x='fall', y='log_mass', data=df,
            hue='fall',
            palette={'Fell':'#58a6ff','Found':'#f78166'},
            legend=False)
plt.title("Mass Distribution: Fell vs Found", fontsize=14, fontweight='bold')
plt.grid(alpha=0.2)
plt.show()


# PLOT 8: YEARLY TREND

plt.figure()
yearly = df.groupby('year').size()
plt.plot(yearly.index, yearly.values, color='#3fb950')
plt.title("Yearly Meteorite Discoveries", fontsize=14, fontweight='bold')
plt.grid(alpha=0.2)
plt.show()


# PLOT 9: WORLD MAP

plt.figure()
plt.scatter(df['reclong'], df['reclat'], alpha=0.3, color='#ffa657')
plt.title("Global Meteorite Distribution", fontsize=14, fontweight='bold')
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.grid(alpha=0.2)
plt.show()

# ML MODEL

features = ['year', 'reclat', 'reclong']
X = df[features]
y = df['log_mass']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n📊 ML Results:")
print("R2 Score:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))







# EXTRA ML OUTPUT (PRO LEVEL)


# 1️RMSE
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE:", rmse)

# 2️Regression Coefficients Table
coef_df = pd.DataFrame({
    'Feature': features,
    'Coefficient': model.coef_
})

print("\n Feature Importance (Coefficients):")
print(coef_df)

# 3️intercept
print("\nIntercept:", model.intercept_)

# 4️Actual vs Predicted Table (sample)
results_df = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred
})

print("\n Sample Predictions:")
print(results_df.head(10))   # first 10 rows

# 5️Residuals Table
results_df['Residual'] = results_df['Actual'] - results_df['Predicted']

print("\n Residuals Sample:")
print(results_df.head(10))

# 6️Save results to CSV (bonus)
results_df.to_csv("model_results.csv", index=False)
print("\nResults saved as model_results.csv")
