import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
# Load Dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/autos/imports-85.data"
# Load data with correct column names
columns = [
 "symboling", "normalized-losses", "make", "fuel-type", "aspiration",
 "num-of-doors", "body-style", "drive-wheels", "engine-location",
 "wheel-base", "length", "width", "height", "curb-weight", "engine-type",
 "num-of-cylinders", "engine-size", "fuel-system", "bore", "stroke",
 "compression-ratio", "horsepower", "peak-rpm", "city-mpg",
 "highway-mpg", "price"
]
df = pd.read_csv(url, names=columns, na_values="?")
# Select Only Relevant Columns
df = df[["fuel-type", "num-of-doors", "body-style", "engine-size",
 "horsepower", "curb-weight", "highway-mpg", "price"]]
print("Dataset Preview (Key Features):")
print(df.head())
#Data Cleaning
df = df.dropna()
df["price"] = df["price"].astype(float)
# Create price category (Low, Medium, High)
df["price_category"] = pd.cut(df["price"],
 bins=[0, 10000, 20000, 50000],
 labels=["Low", "Medium", "High"])
# Encode categorical variables
cat_cols = ["fuel-type", "num-of-doors", "body-style"]
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
X = df.drop(["price", "price_category"], axis=1)
y = df["price_category"]
# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
random_state=42)
# Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# Define Models
models = {
 "Logistic Regression": LogisticRegression(max_iter=1000),
 "Random Forest": RandomForestClassifier(n_estimators=100, 
random_state=42),
 "SVM": SVC(kernel='rbf', random_state=42)
}
# Train and Evaluate Models
results = {}
for name, model in models.items():
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 acc = accuracy_score(y_test, y_pred)
 report = classification_report(y_test, y_pred, output_dict=True)
 results[name] = {
 'Accuracy': acc,
 'Precision': report['weighted avg']['precision'],
 'Recall': report['weighted avg']['recall'],
 'F1-score': report['weighted avg']['f1-score']
 }
 print(f"\n {name} Results:")
 print(classification_report(y_test, y_pred))
 print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
results_df = pd.DataFrame(results).T
print("\n🔹 Model Performance Summary:")
print(results_df)
#Visualization
plt.figure(figsize=(8,5))
sns.barplot(x=results_df.index, y=results_df["Accuracy"])
plt.title("Model Accuracy Comparison on Automobile Dataset")
plt.ylabel("Accuracy")
plt.xlabel("Algorithm")
plt.ylim(0, 1)
plt.show()