from src.preprocessing import load_and_preprocess
from src.models import train_all_models
from src.evaluation import evaluate_all

if __name__ == '__main__':
    print('=== Chargement des données ===')
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = load_and_preprocess()
    print('\n=== Entraînement des modèles ===')
    results = train_all_models(X_train, y_train, X_val, y_val)
    print('\n=== Évaluation finale ===')
    evaluate_all(results, X_test, y_test)
    print('\nProjet terminé ! Résultats dans results/')