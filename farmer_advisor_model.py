import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import io

# Assuming the CSV content is provided as a string (in practice, replace with full CSV string)
csv_content = """Farm_ID,Soil_pH,Soil_Moisture,Temperature_C,Rainfall_mm,Crop_Type,Fertilizer_Usage_kg,Pesticide_Usage_kg,Crop_Yield_ton,Sustainability_Score
1,7.073642684748378,49.14535876397696,26.66815662497483,227.8909122156477,Wheat,131.6928438033121,2.958214627794372,1.5769199239944838,51.91364942129485
2,6.236931178393061,21.496115385280156,29.32534237075326,244.01749330098983,Soybean,136.3704915665747,19.20477028818854,3.824685657452959,47.15907682234932
3,5.922334984917588,19.469042329438082,17.6664142709232,141.11052082022786,Corn,99.72521025266681,11.041065642810384,1.1331976262416603,50.148418411936426
4,6.845119841700978,27.97423365959013,17.188722198804673,156.78566341441285,Wheat,194.8323963952749,8.806270972850378,8.870540370316064,89.76455694923243
5,6.934170571746167,33.63767886268485,23.603898977397098,77.85936215956802,Corn,57.271266671217695,3.7475534903293206,8.779317423442908,51.03394070553181
6,6.133678815937643,15.940529813652539,30.45137754539481,296.62149867780744,Rice,96.48208665284423,3.268164821621988,2.0437081720414625,23.025533664798893
7,7.406252115902882,41.55515223127636,25.76916060094756,54.34663988150719,Soybean,159.20789472237539,13.671459324872123,6.177211062248057,88.8686978195076
8,7.020796376709596,35.170097718239944,22.719703033371623,292.3587912302416,Soybean,180.44336821033568,18.568839659570642,5.218131637064065,44.01634435130421
9,5.5336152051558765,12.669235566536422,15.348648374565194,183.9309877101921,Wheat,191.52701063844742,3.2366151302764496,7.801282070734073,80.16406770740036
10,6.273581603345996,13.355533914843605,23.034760078295587,199.65149434264012,Soybean,58.52286049384958,13.674733109880757,6.221388077188259,82.92912015630668
"""  # Note: In full implementation, include the entire CSV content here

# For demonstration, using a subset; replace with full data
df = pd.read_csv(io.StringIO(csv_content))

print(df)

print(df['Crop_Type'].isnull().sum())

crop_count = df['Crop_Type'].value_counts()
print(crop_count)

print(df['Crop_Type'].isnull().sum())

plt.figure(figsize=(10,8))
plt.pie(crop_count, labels = crop_count.index, autopct = "%5.2f%%", startangle = 180)
plt.title('Crop Type Distribution')
plt.show()

# Additional Data Visualizations
# Set style for better plots
sns.set_style("whitegrid")

# 1. Histogram of Crop Yield
plt.figure(figsize=(8, 6))
plt.hist(df['Crop_Yield_ton'], bins=10, edgecolor='black', alpha=0.7)
plt.title('Distribution of Crop Yield')
plt.xlabel('Crop Yield (tons)')
plt.ylabel('Frequency')
plt.show()

# 2. Scatter plots of key features vs Crop Yield
key_features = ['Soil_pH', 'Soil_Moisture', 'Temperature_C', 'Rainfall_mm', 'Fertilizer_Usage_kg', 'Pesticide_Usage_kg']
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.ravel()

for i, feature in enumerate(key_features):
    axes[i].scatter(df[feature], df['Crop_Yield_ton'], alpha=0.6)
    axes[i].set_title(f'{feature} vs Crop Yield')
    axes[i].set_xlabel(feature)
    axes[i].set_ylabel('Crop Yield (tons)')

plt.tight_layout()
plt.show()

# 3. Correlation Heatmap
numerical_df = df[key_features + ['Crop_Yield_ton']]
plt.figure(figsize=(10, 8))
sns.heatmap(numerical_df.corr(), annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Matrix of Numerical Features and Crop Yield')
plt.show()

# 4. Boxplot of Crop Yield by Crop Type
plt.figure(figsize=(10, 6))
sns.boxplot(x='Crop_Type', y='Crop_Yield_ton', data=df)
plt.title('Crop Yield Distribution by Crop Type')
plt.xticks(rotation=45)
plt.show()

# Continue building the model for predicting Crop_Yield_ton

# Data Preprocessing
# Drop Farm_ID as it's not useful for prediction
df = df.drop('Farm_ID', axis=1)

# Separate features and target
X = df.drop('Crop_Yield_ton', axis=1)
y = df['Crop_Yield_ton']

# Handle categorical variable 'Crop_Type' with OneHotEncoder
encoder = OneHotEncoder(sparse_output=False, drop='first')
crop_encoded = encoder.fit_transform(X[['Crop_Type']])
crop_df = pd.DataFrame(crop_encoded, columns=encoder.get_feature_names_out(['Crop_Type']))

# Combine encoded crop type with numerical features
X_numerical = X.drop('Crop_Type', axis=1)
X = pd.concat([X_numerical.reset_index(drop=True), crop_df.reset_index(drop=True)], axis=1)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Enhanced Model Evaluation
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse:.4f}")
print(f"Root Mean Squared Error: {rmse:.4f}")
print(f"Mean Absolute Error: {mae:.4f}")
print(f"R² Score: {r2:.4f}")

# Feature importance (coefficients for linear regression)
feature_names = X.columns
coefficients = pd.DataFrame({'Feature': feature_names, 'Coefficient': model.coef_})
print("\nFeature Coefficients:")
print(coefficients.sort_values(by='Coefficient', key=abs, ascending=False))

# Evaluation Visualizations
# 1. Actual vs Predicted Plot
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Crop Yield (tons)')
plt.ylabel('Predicted Crop Yield (tons)')
plt.title('Actual vs Predicted Crop Yield')
plt.show()

# 2. Residual Plot
residuals = y_test - y_pred
plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residuals, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Crop Yield (tons)')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.show()

# 3. Histogram of Residuals
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=10, edgecolor='black', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Distribution of Residuals')
plt.show()

# Example prediction for a new farm (suggestion/protection)
# New data: Soil_pH=6.5, Soil_Moisture=30, Temp=25, Rainfall=150, Crop_Type=Corn, Fertilizer=100, Pesticide=10, Sustainability=70
new_data = pd.DataFrame({
    'Soil_pH': [6.5],
    'Soil_Moisture': [30],
    'Temperature_C': [25],
    'Rainfall_mm': [150],
    'Fertilizer_Usage_kg': [100],
    'Pesticide_Usage_kg': [10],
    'Sustainability_Score': [70]
})

# Encode the Crop_Type for new data
new_crop_encoded = encoder.transform(pd.DataFrame({'Crop_Type': ['Corn']}))
new_crop_df = pd.DataFrame(new_crop_encoded, columns=encoder.get_feature_names_out(['Crop_Type']))

# Combine
new_X = pd.concat([new_data.reset_index(drop=True), new_crop_df.reset_index(drop=True)], axis=1)

predicted_yield = model.predict(new_X)[0]
print(f"\nPredicted Crop Yield for new farm: {predicted_yield:.2f} tons")

# To suggest/protect: Based on coefficients, optimize features like increasing Fertilizer if positive coeff, etc.
# For full data, this would be more accurate.


