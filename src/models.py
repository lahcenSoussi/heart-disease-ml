from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from preprocessing import *
# Dictionnaire de modèles avec leurs hyperparamètres
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'KNN':                 KNeighborsClassifier(n_neighbors=5),
    'SVM':                 SVC(kernel='rbf', C=1.0, probability=True, random_state=42),
    'Decision Tree':       DecisionTreeClassifier(max_depth=5, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
}
# Entraînement et évaluation sur validation 
results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    val_acc = accuracy_score(y_val, model.predict(X_val_scaled))
    results[name] = {'model': model, 'val_accuracy': val_acc}
    print(f'{name:<25} | Val Accuracy: {val_acc:.4f}')
# Sélection du meilleur modèle
best_name = max(results, key=lambda k: results[k]['val_accuracy'])
best_model = results[best_name]['model']
print(f'\nMeilleur modèle: {best_name}')


from sklearn.model_selection import GridSearchCV
# Grille d'hyperparamètres pour Random Forest
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth':    [None, 5, 10, 20],
    'min_samples_split': [2, 5, 10],
}
grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)
grid_search.fit(X_train_scaled, y_train)
print('Meilleurs hyperparamètres:', grid_search.best_params_)
print('Meilleur score CV:', grid_search.best_score_)
best_model = grid_search.best_estimator_