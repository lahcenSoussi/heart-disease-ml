import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split 

from sklearn.preprocessing import StandardScaler 

df = pd.read_csv('data/heart.csv') 

print('Shape:', df.shape)
print(df.head())
print(df.info())
print(df.describe())
print('Valeurs manquantes:')   
print(df.isnull().sum())
print('Distribution target:') 
print(df['target'].value_counts())

plt.figure(figsize=(12, 10)) 
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm') 
plt.title('Matrice de Corrélation - Heart Disease Dataset') 
plt.tight_layout() 
plt.savefig('results/figures/correlation_heatmap.png', dpi=150) 
plt.show()

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
features = ['age', 'chol', 'trestbps', 'thalach', 'cp', 'ca']
for i, feat in enumerate(features):
    ax = axes[i//3][i%3]
    df[feat].hist(ax=ax, bins=20, color='steelblue', edgecolor='white')
    ax.set_title(f'Distribution: {feat}')
plt.tight_layout()
plt.savefig('results/figures/feature_distributions.png', dpi=150)
plt.show()

# Séparation features (X) et cible (y) 
X = df.drop('target', axis=1)
y = df['target']
print(f'Features shape: {X.shape}')
print(f'Target shape:   {y.shape}')

# 1ère division : 80% train+val, 20% test
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
# 2ème division : 75% train, 25% validation (du trainval)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.25, random_state=42, stratify=y_trainval
)
print(f'Train:      {X_train.shape[0]} patients ({X_train.shape[0]/len(df)*100:.0f}%)')
print(f'Validation: {X_val.shape[0]} patients ({X_val.shape[0]/len(df)*100:.0f}%)')
print(f'Test:       {X_test.shape[0]} patients ({X_test.shape[0]/len(df)*100:.0f}%)')

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit + transform
X_val_scaled   = scaler.transform(X_val)         # transform seulement
X_test_scaled  = scaler.transform(X_test)        # transform seulement
print('Moyenne après normalisation:', X_train_scaled.mean().round(3))
print('Écart-type après normalisation:', X_train_scaled.std().round(3))

