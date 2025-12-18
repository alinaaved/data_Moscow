import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
from scipy import stats


# Чтение данных из файла
data = pd.read_csv('Москва_2021.txt', header=None, names=['age'])

frequency_distribution = data['age'].value_counts().sort_index()
df=pd.DataFrame({'age': frequency_distribution.index, 'crime_frequency': frequency_distribution.values})

# Вычисление коэффициента линейной корреляции
correlation_coefficient = df['age'].corr(df['crime_frequency'])
print(f'Коэффициент линейной корреляции: {correlation_coefficient}')

# Проверка значимости коэффициента корреляции

alpha = 0.05
n=len(df)
# Расчет t-статистики
t = correlation_coefficient* np.sqrt((n - 2) / (1 - correlation_coefficient**2))

# Определение критического значения
alpha = 0.05
k = n - 2
t_critical = stats.t.ppf(1 - alpha/2, k)

# Проверка гипотезы
if abs(t) > t_critical:
    print("Отклоняем нулевую гипотезу: существует значимая связь.")
else:
    print("Не отклоняем нулевую гипотезу: связь незначима.")

# Построение корреляционного поля
plt.scatter(df['age'], df['crime_frequency'])
plt.title('Корреляционное поле')
plt.xlabel('Возраст преступника')
plt.ylabel('Частота преступлений')
plt.grid()
plt.show()

# Группировка данных по возрастным категориям из л/р 3 (7 групп равных интервалов)
# Определяем параметры для группировки
min_age = int(np.min(data))
max_age = int(np.max(data))
num_groups = 7
interval_width = int(np.ceil((max_age - min_age) / num_groups))

# Создаем интервалы
bins = np.arange(min_age, max_age + interval_width, interval_width)
observed_freq, _ = np.histogram(data, bins=bins)

# Вычисляем групповые средние
grouped_averages = []
for i in range(len(observed_freq)):
    lower_bound = bins[i]
    upper_bound = bins[i + 1]
    values_in_group = data[(data >= lower_bound) & (data < upper_bound)]
    grouped_average = np.mean(values_in_group)
    grouped_averages.append(grouped_average)

# Общее количество наблюдений
N_total = len(data)

# Вычисляем общую среднюю по формуле
overall_mean = np.sum([grouped_averages[j] * observed_freq[j] for j in range(len(grouped_averages))]) / N_total

# Вычисляем общую дисперсию
total_variance = np.sum((data - overall_mean)**2) / N_total

# Вычисляем межгрупповую дисперсию
between_group_variance = np.sum(observed_freq * (grouped_averages - overall_mean) ** 2) / N_total

# Эмпирическое корреляционное отношение
eta_squared = between_group_variance / total_variance
eta = eta_squared**0.5

# Вывод результатов
print("Общая дисперсия:", total_variance)
print("Межгрупповая дисперсия:", between_group_variance )
print("Эмпирическое корреляционное отношение:", eta)