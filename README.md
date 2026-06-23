# Codealpha_intership_task-
Task 1: Iris Flower Classification using RandomForestClassifier | Achieved 100% Accuracy | CodeAlpha Data Science Internship
-----------------------------------
Import pandas as pd
From sklearn.datasets import load_iris
From sklearn.model_selection import train_test_split
From sklearn.ensemble import RandomForestClassifier
From sklearn.metrics import accuracy_score

iris = load_iris()
x = iris.data
y = iris.target

df = pd.DataFrame(x, columns=iris.feature_names)
df['species'] = y
print(df.head())

# For data Training & Test
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()
model.fit(x_train, y_train)

predictions = model.predict(x_test)
accuracy = accuracy_score(y_test, predictions)
print("Accuracy of Model", accuracy * 100, "%")
