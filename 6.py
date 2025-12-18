import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
from scipy import stats

# Чтение данных из файла
data = pd.read_csv('Статистика_По_РФ.txt', header=None, names=['year', 'x1', 'x2', 'x3', 'x4', 'x5', 'x6', 'y'])

#print(data)

C = data[['x1', 'x2', 'x3', 'x4', 'x5', 'x6']].values  # независимые переменные
y = data['y'].values  # зависимая переменная

# Добавление столбеца единичных значений для расчета свободного члена (intercept)
C = np.column_stack((np.ones(C.shape[0]), C))

# Вычисление коэффициентов с использованием формулы МНК: theta = (C^T * C)^-1 * C^T * y
C_T = C.T  # транспонированная матрица С
theta = np.linalg.inv(C_T @ C) @ C_T @ y

print(pd.DataFrame({'Коэффициенты модели': theta}))
print(f'Уравнение модели: y = {theta[0]} + {theta[1]} * x1 + {theta[2]} * x2 + {theta[3]} * x3 + {theta[4]} * x4 + {theta[5]} * x5 + {theta[6]} * x6')

# Прогнозируемые значения y_hat
y_predict = C @ theta
data['y_predict'] = y_predict

# Остатки (xi) (это кси, а не х i-й)
xi = y - y_predict
data['xi'] = xi

# Среднее значение y (y_bar)
y_avg = np.mean(y)

# Отклонения (delta)
delta = y - y_avg
data['delta'] = delta

# Коэффициент детерминации R^2
R_squared = 1 - (np.sum(xi**2) / np.sum(delta**2)) # 0.9767

print(data)

print('Среднее значение y (y_avg): ', y_avg)
print('Коэффициент детерминации R^2: ', R_squared)

data = pd.read_csv('Москва_2021.txt', header=None, names=['age'])

frequency_distribution = data['age'].value_counts().sort_index()
df=pd.DataFrame({'x': frequency_distribution.index, 'y': frequency_distribution.values})

'''
order=5

coefficients = np.polyfit(df['x'], df['y'], order)
poly_eqn_str = " + ".join([f"{coeff:.4f}*x^{order-i}" for i, coeff in enumerate(coefficients)])
print(f"Уравнение модели: y = {poly_eqn_str}")

# Вычисление R^2
predicted_y = np.polyval(coefficients, df['x'])
ss_residuals = np.sum((df['y'] - predicted_y) ** 2)
ss_total = np.sum((df['y'] - np.mean(df['y'])) ** 2)
r_squared = 1 - (ss_residuals / ss_total)
print(f"Коэффициент детерминации R^2: {r_squared:.4f}")
'''

df['x1']=df['x']
df['x2']=df['x']**2
df['x3']=df['x']**3
df['x4']=df['x']**4
df['x5']=df['x']**5

C = df[['x1', 'x2', 'x3', 'x4', 'x5']].values  # независимые переменные
y = df['y'].values  # зависимая переменная

# Добавление столбеца единичных значений для расчета свободного члена (intercept)
C = np.column_stack((np.ones(C.shape[0]), C))

# Вычисление коэффициентов с использованием формулы МНК: theta = (C^T * C)^-1 * C^T * y
C_T = C.T  # транспонированная матрица С
theta = np.linalg.inv(C_T @ C) @ C_T @ y

print(pd.DataFrame({'Коэффициенты модели': theta}))
print(f'Уравнение модели: y = {theta[0]} + {theta[1]} * x1 + {theta[2]} * x2 + {theta[3]} * x3 + {theta[4]} * x4 + {theta[5]} * x5 ')

# Прогнозируемые значения y_hat
y_predict = C @ theta
df['y_predict'] = y_predict

# Остатки (xi) (это кси, а не х i-й)
xi = y - y_predict
df['xi'] = xi

# Среднее значение y (y_bar)
y_avg = np.mean(y)

# Отклонения (delta)
delta = y - y_avg
df['delta'] = delta

# Коэффициент детерминации R^2
R_squared = 1 - (np.sum(xi**2) / np.sum(delta**2)) # 0.9767

print(df)

print('Среднее значение y (y_avg): ', y_avg)
print('Коэффициент детерминации R^2: ', R_squared)