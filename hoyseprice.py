import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing


# 1️⃣ Load dataset
df = fetch_california_housing()
dataset = pd.DataFrame(df.data, columns=df.feature_names)

# 2️⃣ Independent and dependent features
X = dataset
y = df.target

# 3️⃣ Train-test split
from sklearn.model_selection import train_test_split, cross_val_score
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 4️⃣ Standardization
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5️⃣ Train Linear Regression model
from sklearn.linear_model import LinearRegression
regression = LinearRegression()
regression.fit(X_train, y_train)

# 6️⃣ Cross-validation
mse = cross_val_score(regression, X_train, y_train, scoring='neg_mean_squared_error', cv=5)
print("Average CV MSE:", np.mean(mse))

# 7️⃣ Prediction on test set
reg_pred = regression.predict(X_test_scaled)

# 8️⃣ Plot residuals
sns.displot(reg_pred - y_test, kind='kde')
plt.show()

# 9️⃣ R^2 score
from sklearn.metrics import r2_score
score = r2_score(y_test, reg_pred)
print("R^2 Score:", score)

# 🔹 User input for prediction
print("\nEnter values for the following features:")

user_input = []
for feature in df.feature_names:
    val = float(input(f"{feature}: "))
    user_input.append(val)

# Convert input to DataFrame and scale
user_input_df = pd.DataFrame([user_input], columns=df.feature_names)
user_input_scaled = scaler.transform(user_input_df)

# Predict house price
predicted_price = regression.predict(user_input_scaled)

# Convert to dollars
predicted_dollars = predicted_price[0] * 100000

# Show nicely formatted output
print(f"\nPredicted House Price: ${predicted_dollars:,.0f}")  # comma and no decimals