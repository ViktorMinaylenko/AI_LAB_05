import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay


def plot_data(X, y, title="Дані"):
    plt.figure(figsize=(6, 5))
    for class_value, color, label in zip(
        [0, 1],
        ['#FFD90F', '#00AEEF'],  # жовтий Гомера та синій неба
        ['Клас 0 (жовтий)', 'Клас 1 (блакитний)']
    ):
        plt.scatter(X[y == class_value, 0], X[y == class_value, 1],
                    s=60, c=color, label=label, edgecolors='black', linewidth=0.5)
    plt.title(title, fontsize=13, fontweight='bold', color='#2C2C2C')
    plt.xlabel("Ознака 1", fontsize=11)
    plt.ylabel("Ознака 2", fontsize=11)
    plt.legend(facecolor='white', framealpha=1, shadow=True)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()


def train_and_evaluate(X_train, X_test, y_train, y_test, classifier, title_suffix=""):
    classifier.fit(X_train, y_train)
    y_pred = classifier.predict(X_test)

    print(f"=== Класифікація {title_suffix} ===")
    print(classification_report(y_test, y_pred))

    ConfusionMatrixDisplay.from_estimator(classifier, X_test, y_test)
    plt.title(f"Матриця невідповідностей ({title_suffix})")
    plt.show()



data = np.loadtxt('data_imbalance.txt', delimiter=',')
X, y = data[:, :-1], data[:, -1].astype(int)

plot_data(X, y, title="Вхідні дані з дисбалансом класів")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=5)

clf_unbalanced = ExtraTreesClassifier(n_estimators=100, max_depth=4, random_state=0)
train_and_evaluate(X_train, X_test, y_train, y_test, clf_unbalanced, "без балансування")

clf_balanced = ExtraTreesClassifier(n_estimators=100, max_depth=4, random_state=0, class_weight='balanced')
train_and_evaluate(X_train, X_test, y_train, y_test, clf_balanced, "з балансуванням")
