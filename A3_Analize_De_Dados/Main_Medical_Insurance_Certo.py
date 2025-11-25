# -*- coding: cp1252 -*-
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
import matplotlib.pyplot as plt
import seaborn as sns

# Configuração para não cortar colunas no print
pd.set_option('display.max_columns', None)

caminho = r'C:\Users\bianc\Desktop\Projetos\A3_Analize_De_Dados\BancoDeDados\medical_insurance.csv'

# Tenta ler (tratamento de erro de encoding)
try:
    medicalInsurance = pd.read_csv(caminho, keep_default_na=False)
except:
    medicalInsurance = pd.read_csv(caminho, encoding='cp1252', keep_default_na=False)

# Pega apenas as 10.000 primeiras linhas para agilidade
print(f"Total original: {len(medicalInsurance)}")
if len(medicalInsurance) > 10000:
    medicalInsurance = medicalInsurance.sample(n=10000, random_state=42)
    print("Reduzido para 10.000 linhas para analise rapida.")

# Estas colunas contem valores financeiros que atrapalham os modelos (Data Leakage)
cols_to_drop = [
    'person_id', 
    'annual_premium', 
    'monthly_premium', 
    'total_claims_paid', 
    'avg_claim_amount'
]
# Remove as colunas se existirem
cols_existentes_para_remover = [c for c in cols_to_drop if c in medicalInsurance.columns]
medicalInsurance = medicalInsurance.drop(columns=cols_existentes_para_remover)

print("primeiras 5 linhas:")
print(medicalInsurance.head())

# Lista de colunas que transformaremos de string para bool/int
cols_dummies = ['sex', 'region', 'urban_rural', 'education', 'marital_status', 
                'employment_status', 'smoker', 'alcohol_freq', 'plan_type', 'network_tier']

# Garante que só tentamos transformar colunas que ainda existem
cols_dummies = [c for c in cols_dummies if c in medicalInsurance.columns]

medicalInsuranceTratado = pd.get_dummies(medicalInsurance, columns=cols_dummies, drop_first=True)

# definindo parametros
# A coluna alvo é 'annual_medical_cost'
y = medicalInsuranceTratado['annual_medical_cost']
x = medicalInsuranceTratado.drop(['annual_medical_cost'], axis=1)

# Treino e Teste
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

print(f"Total de dados de treino: {X_train.shape[0]} linhas")
print(f"Total de dados de teste: {X_test.shape[0]} linhas")

# --- MODELO 1: Regressao Linear ---
medicalInsuranceTratadoLinear = LinearRegression()
medicalInsuranceTratadoLinear.fit(X_train, y_train)
pred_linear = medicalInsuranceTratadoLinear.predict(X_test)
r2_linear = r2_score(y_test, pred_linear)
rmse_linear = np.sqrt(mean_squared_error(y_test, pred_linear))

# Calculo Acuracia
mape_linear = np.mean(np.abs((y_test - pred_linear) / y_test)) * 100
acc_linear = 100 - mape_linear

print("\n------Resultado Regressao Linear------")
print(f"R2 Score: {r2_linear:.4f}")
print(f"RMSE: $ {rmse_linear:.2f}")
print(f"Acuracia Estimada: {acc_linear:.2f}%")

# --- MODELO 2: Random Forest ---
medicalInsuranceTratadoRandomForest = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
medicalInsuranceTratadoRandomForest.fit(X_train, y_train)
pred_rf = medicalInsuranceTratadoRandomForest.predict(X_test)
r2_rf = r2_score(y_test, pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, pred_rf))

# Calculo Acuracia
mape_rf = np.mean(np.abs((y_test - pred_rf) / y_test)) * 100
acc_rf = 100 - mape_rf

print("\n------Resultado Random Forest------")
print(f"R2 Score: {r2_rf:.4f}")
print(f"RMSE: $ {rmse_rf:.2f}")
print(f"Acuracia Estimada: {acc_rf:.2f}%")

# --- MODELO 3: Redes Neurais ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

medicalInsuranceTratadoRedesNeurais = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42, early_stopping=True)
medicalInsuranceTratadoRedesNeurais.fit(X_train_scaled, y_train)
pred_nn = medicalInsuranceTratadoRedesNeurais.predict(X_test_scaled)
r2_nn = r2_score(y_test, pred_nn)
rmse_nn = np.sqrt(mean_squared_error(y_test, pred_nn))

# Calculo Acuracia
mape_nn = np.mean(np.abs((y_test - pred_nn) / y_test)) * 100
acc_nn = 100 - mape_nn

print("\n------Resultado Rede Neural------")
print(f"R2 Score: {r2_nn:.4f}")
print(f"RMSE: $ {rmse_nn:.2f}")
print(f"Acuracia Estimada: {acc_nn:.2f}%")

# --- Visualização de Importância (Random Forest) ---
print("\n------------------------------------------------")
print("Fatores que mais aumentam o custo (Random Forest)")
print("------------------------------------------------")

nomes_colunas = x.columns
importancias = pd.Series(medicalInsuranceTratadoRandomForest.feature_importances_, index=nomes_colunas)
importancias_ordenadas = importancias.sort_values(ascending=False)

print(importancias_ordenadas.head(10))

# Gráfico Top 15
top_15_features = importancias_ordenadas.head(15)

plt.figure(figsize=(10, 8))
sns.barplot(x=top_15_features.values, y=top_15_features.index, palette="viridis")
plt.title('Top 15 Fatores de Custo (Random Forest)')
plt.xlabel('Importancia')
plt.ylabel('Fator')
plt.tight_layout()
plt.show()