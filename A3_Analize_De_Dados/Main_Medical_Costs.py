# -*- coding: utf-8 -*-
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


caminho = r'C:\Users\bianc\Desktop\Projetos\A3_Analize_De_Dados\BancoDeDados\medical_costs.csv'

# Tenta ler o arquivo
try:
    df = pd.read_csv(caminho, encoding='utf-8')
except UnicodeDecodeError:
    print("UTF-8 falhou, tentando Latin-1/CP1252...")
    df = pd.read_csv(caminho, encoding='cp1252')

if not df.empty:
    print("--- Dados Carregados ---")
    
    # Definição da coluna alvo
    colunaAlvo = 'Medical Cost' 
    if colunaAlvo not in df.columns:
        # Procura inteligente pela coluna de custo
        cols_possiveis = [c for c in df.columns if 'Cost' in c or 'Price' in c]
        if cols_possiveis:
            colunaAlvo = cols_possiveis[0]
    
    print(f"Coluna Alvo: {colunaAlvo}")

    y = df[colunaAlvo]
    X_raw = df.drop(columns=[colunaAlvo])

    # Tratamento de variáveis categóricas de string para booleans
    X = pd.get_dummies(X_raw, drop_first=True)
    feature_names = X.columns.tolist()

    # Escalonamento para regreção linear e redes neurais
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Divisão Treino e Teste
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    print("\n--- Treinando os Modelos... ---")

    #Regressão Linear
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_importance = np.abs(lr.coef_)

    #Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_importance = rf.feature_importances_

    #Rede Neural
   
    mlp = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=2000, random_state=42)
    mlp.fit(X_train, y_train)
    perm_importance = permutation_importance(mlp, X_test, y_test, n_repeats=5, random_state=42)
    mlp_importance = perm_importance.importances_mean

    # Normalização para o Gráfico
    def normalize(v):
        range_v = np.max(v) - np.min(v)
        if range_v == 0: return v 
        return (v - np.min(v)) / range_v

    results_df = pd.DataFrame({
        'Fator': feature_names,
        'Regressao Linear': normalize(lr_importance),
        'Random Forest': normalize(rf_importance),
        'Rede Neural': normalize(mlp_importance)
    })

    results_df = results_df.sort_values(by='Random Forest', ascending=False)

    # Visualização
    results_melted = results_df.melt(id_vars='Fator', var_name='Modelo', value_name='Importancia')

    plt.figure(figsize=(12, 8))
    sns.barplot(x='Importancia', y='Fator', hue='Modelo', data=results_melted, palette='viridis')
    plt.title('Fatores que mais impactam no Custo Medico')
    plt.xlabel('Importancia Relativa (Normalizada)')
    plt.ylabel('Variaveis')
    plt.tight_layout()
    plt.show()

else:
    print("Erro critico: O DataFrame esta vazio.")