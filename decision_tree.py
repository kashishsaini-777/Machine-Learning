# Decision Tree using ID3 and Gini with diagrams

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

feature_names = iris.feature_names
class_names = iris.target_names

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- ID3 (Entropy) ----------------

id3 = DecisionTreeClassifier(criterion="entropy", random_state=42)
id3.fit(X_train, y_train)

y_pred_id3 = id3.predict(X_test)

print("ID3 Accuracy:", accuracy_score(y_test, y_pred_id3))

# ID3 Confusion Matrix
cm_id3 = confusion_matrix(y_test, y_pred_id3)

sns.heatmap(cm_id3, annot=True)
plt.title("Confusion Matrix - ID3")
plt.show()

# ID3 Decision Tree Diagram
plt.figure(figsize=(12,8))
plot_tree(
    id3,
    feature_names=feature_names,
    class_names=class_names,
    filled=True
)
plt.title("Decision Tree - ID3 (Entropy)")
plt.show()


# ---------------- Gini ----------------

gini = DecisionTreeClassifier(criterion="gini", random_state=42)
gini.fit(X_train, y_train)

y_pred_gini = gini.predict(X_test)

print("Gini Accuracy:", accuracy_score(y_test, y_pred_gini))

# Gini Confusion Matrix
cm_gini = confusion_matrix(y_test, y_pred_gini)

sns.heatmap(cm_gini, annot=True)
plt.title("Confusion Matrix - Gini")
plt.show()

# Gini Decision Tree Diagram
plt.figure(figsize=(12,8))
plot_tree(
    gini,
    feature_names=feature_names,
    class_names=class_names,
    filled=True
)
plt.title("Decision Tree - Gini Index")
plt.show()