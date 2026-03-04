from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, roc_curve, ConfusionMatrixDisplay) 
import matplotlib.pyplot as plt

from models import *
# Prédictions sur le TEST SET (jamais vu !)
y_pred      = best_model.predict(X_test_scaled)
y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]

# 1. Rapport de classification complet
print('=== RAPPORT DE CLASSIFICATION ===')
print(classification_report(y_test, y_pred,
    target_names=['Sain', 'Malade']))

# 2. AUC-ROC 
auc = roc_auc_score(y_test, y_pred_proba)
print(f'AUC-ROC Score: {auc:.4f}')

# 3. Matrice de confusion 
fig, axes = plt.subplots(1, 2, figsize=(14, 5)) 

# Matrice de confusion 
cm = confusion_matrix(y_test, y_pred) 
disp = ConfusionMatrixDisplay(cm, display_labels=['Sain','Malade']) 
disp.plot(ax=axes[0], cmap='Blues') 
axes[0].set_title('Matrice de Confusion') 
# Courbe ROC 
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
axes[1].plot(fpr, tpr, color='steelblue', lw=2,
    label=f'ROC (AUC = {auc:.3f})')
axes[1].plot([0,1],[0,1], 'k--', label='Aléatoire')
axes[1].set_xlabel('Taux Faux Positifs')
axes[1].set_ylabel('Taux Vrais Positifs')
axes[1].set_title('Courbe ROC')
axes[1].legend()
plt.tight_layout()
plt.savefig('results/figures/evaluation.png', dpi=150)
plt.show()
importances = best_model.feature_importances_
feature_names = X.columns

# Tri par importance décroissante 
indices = np.argsort(importances)[::-1] 
plt.figure(figsize=(10, 6))
plt.barh(range(len(indices)),
         importances[indices],
         color='steelblue', edgecolor='white')
plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
plt.xlabel('Importance (Gini)')
plt.title('Importance des Features — Random Forest')
plt.tight_layout()
plt.savefig('results/figures/feature_importance.png', dpi=150)
plt.show()

from sklearn.metrics import f1_score, precision_score, recall_score 

final_results = {}
for name, info in results.items():
    model = info['model']
    y_p = model.predict(X_test_scaled)
    final_results[name] = {
        'Accuracy':  accuracy_score(y_test, y_p),
        'Precision': precision_score(y_test, y_p),
        'Recall':    recall_score(y_test, y_p),
        'F1-Score':  f1_score(y_test, y_p),
    }

# Tableau de comparaison
results_df = pd.DataFrame(final_results).T
print(results_df.round(4).to_string())
# Graphique de comparaison 
results_df.plot(kind='bar', figsize=(12, 6), colormap='tab10')
plt.title('Comparaison des Modèles ML — Heart Disease')
plt.ylabel('Score')
plt.xticks(rotation=30, ha='right')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('results/figures/model_comparison.png', dpi=150)
plt.show()

print(f'{'Modèle':<25} | {'Train Acc':>10} | {'Test Acc':>10} | {'Diagnostic':>20}') 

print('-' * 72) 

for name, info in results.items(): 

    model = info['model'] 

    train_acc = accuracy_score(y_train, model.predict(X_train_scaled)) 

    test_acc  = accuracy_score(y_test,  model.predict(X_test_scaled)) 

    diff = train_acc - test_acc 

    if diff > 0.10: 

        diag = 'SURAPPRENTISSAGE' 

    elif train_acc < 0.75: 

        diag = 'SOUS-APPRENTISSAGE' 

    else: 

        diag = 'OK - bonne généralisation' 

    print(f'{name:<25} | {train_acc:>10.4f} | {test_acc:>10.4f} | {diag:>20}') 



import joblib
# Sauvegarder le meilleur modèle + le scaler
joblib.dump(best_model, 'results/best_model.pkl')
joblib.dump(scaler,     'results/scaler.pkl')
# Charger et tester le modèle sauvegardé
loaded_model  = joblib.load('results/best_model.pkl')
loaded_scaler = joblib.load('results/scaler.pkl')
# Test sur un nouveau patient (exemple fictif)
nouveau_patient = [[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]]
patient_scaled  = loaded_scaler.transform(nouveau_patient)
prediction = loaded_model.predict(patient_scaled)
probabilite = loaded_model.predict_proba(patient_scaled)[0][1]
print(f'Prédiction : {"Malade" if prediction[0]==1 else "Sain"}')
print(f'Probabilité de maladie cardiaque : {probabilite:.2%}')