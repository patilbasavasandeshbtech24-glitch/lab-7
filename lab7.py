import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
df = pd.read_csv('HR_comma_sep.csv')
print("Exercise")
print("")
print("Exploratory Data Analysis")
retention_summary = df.groupby('left').mean(numeric_only=True)
print("Average feature values for retained (0) and non-retained (1) employees:")
print(retention_summary)
print("\nKey observations from the data:")
print("- Satisfaction Level: Employees who left had a much lower satisfaction level (0.44 vs 0.67).")
print("- Average Monthly Hours: Employees who left worked more hours on average (207 vs 199).")
print("- Promotion in Last 5 Years: A much smaller fraction of employees who left received a promotion.\n")
print("Displaying plot for Salary vs. Retention...")
pd.crosstab(df.salary, df.left).plot(kind='bar')
plt.title('Impact of Employee Salary on Retention')
plt.xlabel('Salary Level')
plt.ylabel('Number of Employees')
plt.xticks(rotation=0)
plt.legend(['Stayed', 'Left'])
plt.tight_layout()
plt.show()
print("Plot window closed.\n")
print("Displaying plot for Department vs. Retention...")
pd.crosstab(df.Department, df.left).plot(kind='bar', figsize=(12, 6))
plt.title('Correlation Between Department and Employee Retention')
plt.xlabel('Department')
plt.ylabel('Number of Employees')
plt.xticks(rotation=45, ha='right')
plt.legend(['Stayed', 'Left'])
plt.tight_layout()
plt.show()
print("Plot window closed.\n")
print("--- Building the Predictive Model ---")
model_features = df[['satisfaction_level', 'average_montly_hours', 'promotion_last_5years', 'salary']]
salary_dummies = pd.get_dummies(model_features.salary, prefix="salary")
df_with_dummies = pd.concat([model_features.drop('salary', axis='columns'), salary_dummies], axis='columns')
X = df_with_dummies
y = df.left
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=10)
model = LogisticRegression()
model.fit(X_train, y_train)
accuracy = model.score(X_test, y_test)
print(f"The accuracy of the logistic regression model is: {accuracy * 100:.2f}%")
print("\nExample predictions (1 = Left, 0 = Stayed):")
print(model.predict(X_test.head()))



print("")
print("insurance data")
print("")
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import seaborn as sns
import math
df = pd.read_csv("insurance_data.csv")
print("First 5 rows of dataset:")
print(df.head())
plt.scatter(df.age, df.bought_insurance, marker='+', color='red')
plt.xlabel("Age")
plt.ylabel("Bought Insurance (0 = No, 1 = Yes)")
plt.title("Age vs Insurance Purchase")
plt.show()
X_train, X_test, y_train, y_test = train_test_split(
    df[['age']], df.bought_insurance, train_size=0.8, random_state=1
)
model = LogisticRegression()
model.fit(X_train, y_train)
y_predicted = model.predict(X_test)
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_predicted)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
print("\nClassification Report:")
print(classification_report(y_test, y_predicted))
print("Accuracy:", accuracy_score(y_test, y_predicted))
print("\nPredicted probabilities (first 5 test cases):")
print(model.predict_proba(X_test)[:5])
def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def prediction_function(age):
    
    z = model.coef_[0][0] * age + model.intercept_[0]
    y = sigmoid(z)
    return y
age = 43
print(f"\nProbability of buying insurance for age {age}: {prediction_function(age):.2f}")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
df = pd.read_csv("weight-height.csv")
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
X = df[['Height', 'Weight']].values
y = df['Gender'].values.reshape(-1, 1)
X = (X - X.mean(axis=0)) / X.std(axis=0)
X = np.hstack([np.ones((X.shape[0], 1)), X])
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
def compute_loss(y, y_pred):
    m = len(y)
    epsilon = 1e-8
    return - (1/m) * np.sum(y * np.log(y_pred + epsilon) + (1-y) * np.log(1 - y_pred + epsilon))
def gradient_descent(X, y, lr=0.01, epochs=1000):
    m, n = X.shape
    theta = np.zeros((n, 1))
    loss_history = []

    for _ in range(epochs):
        z = np.dot(X, theta)
        y_pred = sigmoid(z)
        error = y_pred - y

        grad = (1/m) * np.dot(X.T, error)
        theta -= lr * grad

        loss = compute_loss(y, y_pred)
        loss_history.append(loss)

    return theta, loss_history

theta, loss_history = gradient_descent(X, y, lr=0.1, epochs=1000)

y_pred_prob = sigmoid(np.dot(X, theta))
y_pred = (y_pred_prob >= 0.5).astype(int)

plt.plot(loss_history)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Loss Curve")
plt.show()
cm = confusion_matrix(y, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Female", "Male"],
            yticklabels=["Female", "Male"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

print(classification_report(y, y_pred, target_names=["Female", "Male"]))




