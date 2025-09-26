import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
# 2. Load dataset
data = pd.read_csv("cleaned_data.csv")
# 3. Features and target
X = data[['total_sqft', 'bath', 'balcony', 'site_location', 'bhk']]
y = data['price']
# 4. Define column types
categorical_features = ['site_location']
numeric_features = ['total_sqft', 'bath', 'balcony', 'bhk']
# 5. Preprocessor (encode categorical + scale numeric)
preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
    ('num', StandardScaler(), numeric_features)
])
# 6. Create pipeline (preprocessing + model)
pipe = Pipeline([
    ('preprocessor', preprocessor),
    ('model', LinearRegression())
])
# 7. Train-test split (optional, for checking performance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
# 8. Fit pipeline
pipe.fit(X_train, y_train)
# 9. Evaluate (optional check)
score = pipe.score(X_test, y_test)
print(f"R² score on test data: {score:.2f}")
# 10. Save pipeline (model + preprocessing together)
with open("LinearModel.pkl", "wb") as f:
    pickle.dump(pipe, f)

print("✅ Pipeline saved as LinearModel.pkl")
