import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt

data = np.loadtxt('Москва_2021.txt')

# 1а. Разделение на группы
min_age = int(np.min(data))
max_age = int(np.max(data))
num_groups = 7
interval_width = int(np.ceil((max_age - min_age) / 7))
bins = np.arange(min_age, max_age + interval_width, interval_width)
Xi_ = (bins[:-1] + bins[1:]) / 2 #средние

# Подсчет наблюдаемых частот
observed_freq, _ = np.histogram(data, bins=bins)
l = []
for x, n in zip(Xi_, observed_freq):
  l.extend([x] * n)

mean = np.mean(l) #выборочная средняя
std = np.std(l) 
#print(np.sum(observed_freq))

# Расчет ожидаемых частот
Xi_mean = bins[:-1] - mean

Xi1_mean = bins[1:] - mean

Zi = Xi_mean / std
Zi[0] = -np.inf

Zi1 = Xi1_mean / std
Zi1[-1] = np.inf

FZi = stats.norm.cdf(Zi) - 0.5
FZi1 = stats.norm.cdf(Zi1) - 0.5 

pi = FZi1 - FZi #вероятность попадания х в интервалы (x_i;x_i+1)

n = sum(observed_freq)

df = pd.DataFrame({
    'Zi': Zi,
    'Zi+1': Zi1,
    'Ф(Zi)': FZi,
    'Ф(Zi+1)': FZi1,
    'pi': pi,
    "ni'": n * pi, #теоретическая частота
    'ni': observed_freq
})

degrees_of_freedom = num_groups - 1-2

# 5. Сравнение с критическим значением
alpha = 0.05
critical_value = stats.chi2.ppf(1 - alpha, degrees_of_freedom) #табличное
Hi2 = ((df['ni'] - df["ni'"]) ** 2 / df["ni'"]).sum(axis=0) #критерий пирсона
# 6. Вывод результатов
print(f"#1a Статистика хи-квадрат: {Hi2:.2f}")
print(f"Критическое значение: {critical_value:.2f}")

if Hi2 < critical_value:
  print("Не отвергаем нулевую гипотезу: распределение нормально.")
else:
  print("Отвергаем нулевую гипотезу.")
# 1б. Определение объема выборки для заданной надежности и точности
gamma = 0.95  # надежность
delta = 3     # точность

# Вычисление необходимого объема выборки
z_score = stats.norm.ppf((1 + gamma) / 2)
sample_std = np.std(data, ddof=0)
n = int((z_score * sample_std / delta) ** 2)

# Генерация выборок и расчет выборочных средних
samples = [np.random.choice(data, size=n, replace=True) for _ in range(36)]
sample_means = [np.mean(sample) for sample in samples]

# Интервальный ряд распределения
min_mean = int(np.floor(min(sample_means)))
max_mean = int(np.ceil(max(sample_means)))
bins = np.arange(min_mean, max_mean + 1, 1)
Xi_ = (bins[:-1] + bins[1:]) / 2 #средние

# Вычисление относительных частот
hist, edges = np.histogram(sample_means, bins=bins)
print(hist)
observed_freq, _ = np.histogram(sample_means, bins=bins)
l = []
for x, n in zip(Xi_, observed_freq):
  l.extend([x] * n)

mean = np.mean(l) #выборочная средняя
std = np.std(l) 
# Ожидаемые частоты
Xi_mean = bins[:-1] - mean

Xi1_mean = bins[1:] - mean

Zi = Xi_mean / std
Zi[0] = -np.inf

Zi1 = Xi1_mean / std
Zi1[-1] = np.inf

FZi = stats.norm.cdf(Zi) - 0.5
FZi1 = stats.norm.cdf(Zi1) - 0.5 

pi = FZi1 - FZi #вероятность попадания х в интервалы (x_i;x_i+1)

n = sum(observed_freq)

df = pd.DataFrame({
    'Zi': Zi,
    'Zi+1': Zi1,
    'Ф(Zi)': FZi,
    'Ф(Zi+1)': FZi1,
    'pi': pi,
    "ni'": n * pi, #теоретическая частота
    'ni': observed_freq
})

degrees_of_freedom = len(hist) - 1 -2
print(len(hist))

# 5. Сравнение с критическим значением
alpha = 0.05
critical_value = stats.chi2.ppf(1 - alpha, degrees_of_freedom) #табличное
Hi2 = ((df['ni'] - df["ni'"]) ** 2 / df["ni'"]).sum(axis=0) #критерий пирсона
# 6. Вывод результатов
print(f"#1b Статистика хи-квадрат: {Hi2:.2f}")
print(f"Критическое значение: {critical_value:.2f}")

if Hi2 < critical_value:
  print("Не отвергаем нулевую гипотезу: распределение нормально.")
else:
  print("Отвергаем нулевую гипотезу.")
# Задание 2
# выборки 
sample1 = samples[0]  # Первая выборка
sample2 = samples[1]  # Вторая выборка

# 1. Расчет дисперсий
# Вычисление исправленных выборочных дисперсий
s1_squared = np.var(sample1, ddof=1)
s2_squared = np.var(sample2, ddof=1)

print(s1_squared)
print(s2_squared)

# Вычисление F-статистики
F_statistic = max(s1_squared,s2_squared) / min(s2_squared, s1_squared)

# Степени свободы
n1 = len(sample1)
n2 = len(sample2)
df1 = n1 - 1
df2 = n2 - 1

# Критическое значение для одностороннего теста
alpha = 0.05
F_critical_one_sided = stats.f.ppf(1 - alpha, df1, df2) #табличное

# Критические значения для двустороннего теста
F_critical_two_sided_low = stats.f.ppf(alpha / 2, df2, df1)
F_critical_two_sided_high = stats.f.ppf(1 - alpha / 2, df2, df1)

# Результаты для одностороннего теста
print(f"2а одностороннее F-статистическое значение: {F_statistic}")
print(f"Критическое значение: {F_critical_one_sided}")

if F_statistic > F_critical_one_sided:
    print("Отвергаем нулевую гипотезу для одностороннего теста (H1: D1 > D2).")
else:
    print("Не отвергаем нулевую гипотезу для одностороннего теста.")

# Результаты для двустороннего теста
print(f"2б Двустороннее F-статистическое значение: {F_statistic}")
print(f"Критическое значение: [{F_critical_two_sided_high}]")

if F_statistic < F_critical_two_sided_low or F_statistic > F_critical_two_sided_high:
    print("Отвергаем нулевую гипотезу для двустороннего теста (H1: D1 ≠ D2).")
else:
    print("Не отвергаем нулевую гипотезу для двустороннего теста.")