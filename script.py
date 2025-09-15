import os
import csv
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


end_arquivo = 'vendas_produto_alfa.csv'


df = pd.read_csv(end_arquivo, index_col=0, names=('data', 'vendas', 'dia_da_semana', 'em_promocao', 'feriado_nacional'))
print(df)


#Função para entender os valores que estão nos arquivos
df.dtypes


#Print nas colunas para entender como estão os dados
print(df['data'])
print(df['vendas'])
print(df['dia_da_semana'])
print(df['em_promocao'])
print(df['feriado_nacional'])


#De forma hipotética, assumi que os valores pendentes sejam '?'. A função substituirá por NaN
df.replace('?', np.nan, inplace = True)


# Remover linhas com valores nulos. Preferi remover as linhas
# pois o banco de dados deve ser extenso o suficiente para não
# atrapalhar o resultado
df = df.dropna()


#Tratamento de letras para minúsculas
df['dia_da_semana'] = df['dia_da_semana'].str.lower()


# Padronização de nomes para garantir que os dias sejam lidos
# corretamente pela IA
mapa_padronizado = {
    'seg': 'segunda',
    'segunda-feira': 'segunda',
    'segunda': 'segunda',
    'ter': 'terca',
    'terca-feira': 'terca',
    'terça-feira': 'terca',
    'terça': 'terca',
    'terca': 'terca',
    'qua': 'quarta',
    'quarta-feira': 'quarta',
    'quarta': 'quarta',
    'qui': 'quinta',
    'quinta-feira': 'quinta',
    'quinta': 'quinta',
    'sex': 'sexta',
    'sexta-feira': 'sexta',
    'sexta': 'sexta',
    'sab': 'sabado',
    'sabado': 'sabado',
    'sábado': 'sabado',
    'dom': 'domingo',
    'domingo': 'domingo'
}


df['dia_da_semana'] = df['dia_da_semana'].map(mapa_padronizado)


#Como usarei o modelo ARIMA, ele precisa ter um dataTime para garantir
#boas previsões e coloquei a coluna data como INDEX

df['data'] = pd.to_datetime(df['data'], dayfirst=True, errors='coerce')
df = df.set_index('data')


#Como cada índice é uma data, e uma venda pode ocorrer várias vezes ao dia,
#é necessário a soma de vendas por dia

#df['vendas'] = df['vendas'].resample('D').sum() -> Desse jeito dá erro porque resample não substitui colunas

df_diario = df['vendas'].resample('D').sum()

# Mostra o gráfico para saber os valores de p e q para o modelo ARIMA

# p -> quantos valores passados da própria série temporal são necessários para prever o valor atual
# q -> quantos erros de previsão passados são necessários para prever o valor atual
plot_acf(df_diario, lags=40)
plot_pacf(df_diario, lags=40)


# Criando modelo
## Assumi que o estudo do gráfico resultaria em p, d e q como 1,0,1 respectivamente
p, d, q = 1, 0, 1
model = ARIMA(df_diario, order=(p, d, q))
model_fit = model.fit()
model_summary = model_fit.summary()
model_summary


forecast = model_fit.forecast(steps=14)
datas_futuras = pd.date_range(start=df_diario.index[-1] + pd.Timedelta(days=1), periods=14, freq='D')


# Plot histórico + forecast
plt.figure(figsize=(10,5))
plt.plot(df_diario, label='Histórico')
plt.plot(range(len(df_diario), len(df_diario)+14), forecast, label='Previsão', color='red')
plt.legend()
plt.show()
