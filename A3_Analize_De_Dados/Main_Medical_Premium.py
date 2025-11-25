# -*- coding: cp1252 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error

# Tente carregar o arquivo
caminho = r'C:\Users\bianc\Desktop\Projetos\A3_Analize_De_Dados\BancoDeDados\Medicalpremium.csv'

try:
    medicalPremium = pd.read_csv(caminho, keep_default_na=False)
except:
    medicalPremium = pd.read_csv(caminho, encoding='cp1252', keep_default_na=False)

print("Primeiras 5 linhas:")
print(medicalPremium.head())

print(" ")
print(f"Total de linhas: {len(medicalPremium)}")
print(f"Total de colunas: {len(medicalPremium.columns)}")

colunaAlvo = 'PremiumPrice'

# Removemos ID se existir
colunas_remover = [colunaAlvo]
if 'person_id' in medicalPremium.columns:
    colunas_remover.append('person_id')

x = medicalPremium.drop(columns=colunas_remover)
y = medicalPremium[colunaAlvo]

nomeColuna = x.columns.tolist()

# Escala utilizada tanto para regressão linear quanto para redes neurais
scaler = StandardScaler()
X_scaled = scaler.fit_transform(x)

# Divisão Treino e Teste
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

print("\n--- Treinando os Modelos... ---")

# --- 1. Regressao Linear ---
regrecaoLinear = LinearRegression()
regrecaoLinear.fit(X_train, y_train)
regrecaoLinear_importancia = np.abs(regrecaoLinear.coef_)

# Métricas Linear
pred_lr = regrecaoLinear.predict(X_test)
r2_lr = r2_score(y_test, pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, pred_lr))
mape_lr = np.mean(np.abs((y_test - pred_lr) / y_test)) * 100
acc_lr = 100 - mape_lr

print("\n------ Resultado Regressao Linear ------")
print(f"R2 Score: {r2_lr:.4f}")
print(f"RMSE: $ {rmse_lr:.2f}")
print(f"Acuracia Estimada: {acc_lr:.2f}%")

# --- 2. Random Forest ---
randomForest = RandomForestRegressor(n_estimators=100, random_state=42)
randomForest.fit(X_train, y_train)
randomForestImportancia = randomForest.feature_importances_

# Métricas Random Forest
pred_rf = randomForest.predict(X_test)
r2_rf = r2_score(y_test, pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, pred_rf))
mape_rf = np.mean(np.abs((y_test - pred_rf) / y_test)) * 100
acc_rf = 100 - mape_rf

print("\n------ Resultado Random Forest ------")
print(f"R2 Score: {r2_rf:.4f}")
print(f"RMSE: $ {rmse_rf:.2f}")
print(f"Acuracia Estimada: {acc_rf:.2f}%")

# --- 3. Redes Neurais ---
redesNeurais = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=2000, random_state=42)
redesNeurais.fit(X_train, y_train)

# Permutation Importance para Redes Neurais
importanciaDaPermutacao = permutation_importance(redesNeurais, X_test, y_test, n_repeats=10, random_state=42)
redesNeuraisImportance = importanciaDaPermutacao.importances_mean

# Métricas Rede Neural
pred_nn = redesNeurais.predict(X_test)
r2_nn = r2_score(y_test, pred_nn)
rmse_nn = np.sqrt(mean_squared_error(y_test, pred_nn))
mape_nn = np.mean(np.abs((y_test - pred_nn) / y_test)) * 100
acc_nn = 100 - mape_nn

print("\n------ Resultado Rede Neural ------")
print(f"R2 Score: {r2_nn:.4f}")
print(f"RMSE: $ {rmse_nn:.2f}")
print(f"Acuracia Estimada: {acc_nn:.2f}%")

# --- Visualização ---

# Normalização dos dados para comparação
def normalize(v):
    range_v = np.max(v) - np.min(v)
    if range_v == 0: return v
    return (v - np.min(v)) / range_v

# Criação do DataFrame 
results_df = pd.DataFrame({
    'Fator': nomeColuna,
    'Regressao Linear': normalize(regrecaoLinear_importancia),
    'Random Forest': normalize(randomForestImportancia),
    'Rede Neural': normalize(redesNeuraisImportance)
})

# Ordenação
resultado = results_df.sort_values(by='Random Forest', ascending=False)

print("\n--- Ranking de Fatores que Aumentam o Custo (Normalizado 0 a 1) ---")
print(resultado)

# Gráfico
resultadoGrafico = results_df.melt(id_vars='Fator', var_name='Modelo', value_name='Importancia')

plt.figure(figsize=(12, 8))
sns.barplot(x='Importancia', y='Fator', hue='Modelo', data=resultadoGrafico, palette='viridis')
plt.title('Comparacao: Quais fatores mais impactam no Custo Medico?')
plt.xlabel('Importancia Relativa (Normalizada)')
plt.ylabel('Fatores')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()