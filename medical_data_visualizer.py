import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Importar os dados
df = pd.read_csv("medical_examination.csv")

# 1. Adicionar coluna overweight
df['overweight'] = (df['weight'] / (df['height'] / 100) ** 2).apply(lambda x: 1 if x > 25 else 0)

# 2. Normalizar dados de cholesterol e gluc
df['cholesterol'] = df['cholesterol'].apply(lambda x: 0 if x == 1 else 1)
df['gluc'] = df['gluc'].apply(lambda x: 0 if x == 1 else 1)

# Função para gráfico categórico
def draw_cat_plot():
    # Criar DataFrame para gráfico categórico
    df_cat = pd.melt(df, id_vars=['cardio'],
                     value_vars=['cholesterol', 'gluc', 'smoke', 'alco', 'active', 'overweight'])

    # Agrupar dados
    df_cat = df_cat.groupby(['cardio', 'variable', 'value']).size().reset_index(name='total')

    # Criar gráfico categórico
    fig = sns.catplot(
        x='variable',
        y='total',
        hue='value',
        col='cardio',
        data=df_cat,
        kind='bar'
    ).fig

    return fig

# Função para mapa de calor
def draw_heat_map():
    # 1. Limpar dados
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # 2. Calcular matriz de correlação
    corr = df_heat.corr()

    # 3. Gerar máscara para triângulo superior
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 4. Criar figura e heatmap
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".1f", center=0.0, vmin=-0.1, vmax=0.3, cmap="coolwarm")

    return fig
