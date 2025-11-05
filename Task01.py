import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import argparse

parser = argparse.ArgumentParser(description="Класифікатор на основі ансамблевого навчання")
parser.add_argument('--type', dest='classifier_type', required=False, default='rf',
                    help="Тип класифікатора: 'rf' - випадковий ліс, 'erf' - гранично випадковий ліс")
args = parser.parse_args()

data = np.loadtxt('data_random_forests.txt', delimiter=',')
X, y = data[:, :2], data[:, 2]

class_0 = X[y == 0]
class_1 = X[y == 1]
class_2 = X[y == 2]

plt.figure(figsize=(8, 6))
plt.scatter(class_0[:, 0], class_0[:, 1], marker='s', s=40, color='blue', label='Клас 0')
plt.scatter(class_1[:, 0], class_1[:, 1], marker='o', s=40, color='red', label='Клас 1')
plt.scatter(class_2[:, 0], class_2[:, 1], marker='^', s=40, color='green', label='Клас 2')
plt.title("Вхідні дані")
plt.legend()
plt.grid(True)
plt.show()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

if args.classifier_type == 'erf':
    classifier = ExtraTreesClassifier(n_estimators=50, max_depth=8, random_state=7)
    print("=== Використовується гранично випадковий ліс (Extra Trees) ===")
else:
    classifier = RandomForestClassifier(n_estimators=50, max_depth=8, random_state=7)
    print("=== Використовується випадковий ліс (Random Forest) ===")

classifier.fit(X_train, y_train)

x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))
Z = classifier.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha=0.4, cmap=plt.cm.RdYlBu)
plt.scatter(X[:, 0], X[:, 1], c=y, s=25, edgecolor='k', cmap=plt.cm.RdYlBu)
plt.title("Межі класифікації ({})".format(
    "Extra Trees" if args.classifier_type == 'erf' else "Random Forest"))
plt.show()

y_pred = classifier.predict(X_test)
print("\n=== Звіт про якість класифікації ===")
print(classification_report(y_test, y_pred))

test_points = np.array([[2, 1], [3, 2], [4, 5], [5, 3]])
predicted_probas = classifier.predict_proba(test_points)

print("\n=== Оцінка рівнів довіри (ймовірностей) ===")
for i, point in enumerate(test_points):
    print(f"Точка {point} -> {predicted_probas[i]} (клас {np.argmax(predicted_probas[i])})")

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha=0.4, cmap=plt.cm.RdYlBu)
plt.scatter(test_points[:, 0], test_points[:, 1], c='black', s=80, marker='x', label='Тестові точки')
plt.legend()
plt.title("Розташування тестових точок у просторі ознак")
plt.show()
