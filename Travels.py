# Requisitos: pandas, numpy, scikit-learn, matplotlib
# pip install pandas scikit-learn matplotlib

import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay
import matplotlib.pyplot as plt

# 1) Carregar os dados
# Supondo que você tenha baixado do Portal os arquivos e tenha um arquivo combinado 'Viagem.csv' ou 'viagens.csv'
candidates = ['Viagem.csv', 'viagens.csv', 'Viagems.csv', 'viagem.csv']
csv_path = None
for c in candidates:
    if os.path.exists(c):
        csv_path = c
        break

if not csv_path:
    raise FileNotFoundError("Coloque aqui o CSV de Viagem (baixado do Portal da Transparência) no mesmo diretório do script e renomeie para 'Viagem.csv' ou 'viagens.csv'.")

df = pd.read_csv(csv_path, sep=',', encoding='utf-8', low_memory=False)
print("Linhas/colunas:", df.shape)
print("Colunas disponíveis (amostragem):", list(df.columns)[:50])

# 2) Encontrar coluna de valor/quantia (ex.: 'valor', 'valor_total', 'valor_pago', 'VALOR')
possible_amount_cols = ['valor_total','valor','valor_pago','valorLiquido','VALOR','VALOR_PAGO','valor_pago_liquido']
amount_col = None
for c in possible_amount_cols:
    if c in df.columns:
        amount_col = c
        break
if amount_col is None:
    # tenta achar coluna com nome parecido contendo 'valor' (case-insensitive)
    for c in df.columns:
        if 'valor' in c.lower() or 'VALOR' in c.upper():
            amount_col = c
            break

if amount_col is None:
    raise ValueError("Não encontrei coluna de valor automaticamente. Verifique os nomes das colunas do CSV.")

# 3) Criar variável alvo (exemplo: alta_despesa > 5000)
threshold = 5000.0
df[amount_col] = pd.to_numeric(df[amount_col], errors='coerce').fillna(0.0)
df['alta_despesa'] = (df[amount_col] > threshold).astype(int)

# 4) Selecionar features automaticamente (exemplo robusto)
# - selecionar colunas categóricas com cardinalidade razoável
cat_cols = [c for c in df.select_dtypes(include='object').columns if df[c].nunique() <= 50 and c not in [amount_col]]
# - selecionar colunas numéricas (algumas)
num_cols = [c for c in df.select_dtypes(include=['int64','float64']).columns if c not in [amount_col,'alta_despesa']]

print("Categorias usadas (exemplo):", cat_cols)
print("Numéricas usadas (exemplo):", num_cols[:10])

# 5) Preprocessamento: OneHot para categóricas, passthrough numéricas (trees não exigem escala, mas incluímos scaler opcional)
preprocessor = ColumnTransformer(transformers=[
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse=False), cat_cols),
    ('num', 'passthrough', num_cols)
], remainder='drop')

# 6) Pipeline + Decision Tree
pipe = Pipeline([
    ('pre', preprocessor),
    ('clf', DecisionTreeClassifier(random_state=42))
])

# 7) Train/test split
X = df[cat_cols + num_cols]
y = df['alta_despesa']
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.25, random_state=42)

# 8) Hiperparâmetros para GridSearch (incluindo pruning via ccp_alpha)
param_grid = {
    'clf__criterion': ['gini','entropy'],
    'clf__max_depth': [3, 5, 7, None],
    'clf__min_samples_leaf': [1, 5, 10],
    'clf__ccp_alpha': [0.0, 1e-4, 1e-3]  # cost-complexity pruning
}

search = GridSearchCV(pipe, param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=1)
search.fit(X_train, y_train)

print("Melhores parâmetros:", search.best_params_)
best_model = search.best_estimator_

# 9) Avaliação
y_pred = best_model.predict(X_test)
print(classification_report(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

# Se tiver probabilidade (para ROC AUC)
if hasattr(best_model.named_steps['clf'], "predict_proba"):
    y_proba = best_model.predict_proba(X_test)[:,1]
    try:
        auc = roc_auc_score(y_test, y_proba)
        print("ROC AUC:", auc)
        RocCurveDisplay.from_predictions(y_test, y_proba)
        plt.show()
    except Exception as e:
        pass

# 10) Interpretação: feature importances (mapear nomes depois do OneHot)
# obter nomes das features transformadas
try:
    feature_names = best_model.named_steps['pre'].get_feature_names_out()
except:
    # fallback: criar nomes manualmente
    ohe = best_model.named_steps['pre'].transformers_[0][1]
    ohe_cols = ohe.get_feature_names_out(cat_cols)
    feature_names = list(ohe_cols) + num_cols

importances = best_model.named_steps['clf'].feature_importances_
feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
print("Top 20 features importantes:\n", feat_imp.head(20))

# 11) Plot da árvore (com nomes das features)
plt.figure(figsize=(20,10))
plot_tree(best_model.named_steps['clf'],
          max_depth=4,  # limitar para visualização
          feature_names=feature_names,
          class_names=['baixa','alta'],
          filled=True,
          rounded=True)
plt.show()
