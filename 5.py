import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
from scipy import stats

# Чтение данных из файла
data = pd.read_csv('Москва_2021.txt', header=None, names=['age'])

frequency_distribution = data['age'].value_counts().sort_index()
df=pd.DataFrame({'x': frequency_distribution.index, 'y': frequency_distribution.values}) # x=age y=crime_frequency

#print(df)
def avg1 (a):
    return round((a.iloc[0]+a.iloc[-1])/2, 1)

def avg2 (a):
    return round((a.iloc[0]*a.iloc[-1])**0.5, 1)

def avg3 (a):
    return round((a.iloc[0]*a.iloc[-1]*2)/(a.iloc[0]+a.iloc[-1]), 1)

def experimental (x, y, df):
    x_s = x
    y_s = y
    if (x in df['x']) == False or ((x in df['x']) == True and y == df['y'].iloc[df[df['x'] == x].index[0]]) == False:
        for i in range(1, len(df)):
            if df['x'].iloc[i-1] <= x_s <= df['x'].iloc[i]:
                x_i = df['x'].iloc[i-1]
                y_i = df['y'].iloc[i-1]
                x_next = df['x'].iloc[i]
                y_next = df['y'].iloc[i]
                
                y_s = y_i + (y_next - y_i) * (x_s - x_i) / (x_next - x_i)
                break
    return round(y_s, 1)

dependencies=pd.DataFrame({'structure': ['y = ax + b', 'y = ax**b', 'y = ab**x','y = a + b/x', 'y = 1/(ax + b)', 'y = x/(ax + b)', 'y = a*ln(x) + b'],
                 'x': [avg1(df['x']), avg2(df['x']), avg1(df['x']), avg3(df['x']), avg1(df['x']), avg3(df['x']), avg2(df['x'])],
                 'y': [avg1(df['y']), avg2(df['y']), avg2(df['y']), avg1(df['y']), avg3(df['y']), avg3(df['y']), avg1(df['y'])]})
y_s_list = []
for i in range(len(dependencies)):
    y_s_list.append(experimental(dependencies['x'].iloc[i], dependencies['y'].iloc[i], df))
#print(y_s_list[0])

dependencies['y_s'] = y_s_list
dependencies['ds'] = abs(dependencies['y'] - y_s_list)
#dependencies['ds, %'] = round(dependencies['ds']/sum(y_s_list), 2)
dependencies['ds, %'] = round(dependencies['ds']/sum(df['y'])*100, 2)

print(dependencies)

min_ds_id = dependencies[dependencies['ds'] == min(dependencies['ds'])].index[0]

print('Зависимость, которой соответствует минимальное значение отклонения: ', dependencies['structure'].iloc[min_ds_id], f' ({min_ds_id})')

#Определение показателя степени аппроксимирующего многочлена

def diff(data, order = 1):
    for _ in range(order):
        data = np.diff(data)
    return data

def polynomial_degree(data, lim_percent=2):
    lim = sum(data) * (lim_percent / 100)
    differences = data
    order = 0

    while True:
        differences = abs(diff(differences))
        #print(differences)
        max_difference = max(differences)
        #print(max_difference)
        if max_difference <= lim:
            break

        order += 1

    return order, max_difference, lim

order, max_difference, lim = polynomial_degree(df['y'])

print(f"Показатель степени аппроксимирующего многочлена: {order+1}")
print(f"Максимальная разность: {max_difference}")
print(f"Пороговое значение (2% от суммы частот): {lim}")
