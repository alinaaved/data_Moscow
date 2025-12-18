import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

# 1. Загрузка данных
ages = np.loadtxt('Москва_2021.txt')

# Определение объема выборки для заданной надежности и точности
gamma = 0.95  # надежность
delta = 3     # точность

# Вычисление необходимого объема выборки
z_score = stats.norm.ppf((1 + gamma) / 2)
sample_std = np.std(ages, ddof=1)
n = int((z_score * sample_std / delta) ** 2)

# Генерация 36 выборок и расчет выборочных средних
samples = [np.random.choice(ages, size=n, replace=True) for _ in range(36)]
sample_means = [np.mean(sample) for sample in samples]

# Вывод выборочных средних
print("Выборочные средние:")
for i, mean in enumerate(sample_means, 1):
    print(f'Выборка {i}: {mean:.2f}')

# 2. Интервальный ряд распределения
min_mean = int(np.floor(min(sample_means)))
max_mean = int(np.ceil(max(sample_means)))
bins = np.arange(min_mean, max_mean + 1, 1)

# Вычисление относительных частот
hist, edges = np.histogram(sample_means, bins=bins, density=True)

# Построение гистограммы
plt.hist(sample_means, bins=bins, density=True, alpha=0.5, color='blue', label='Гистограмма')
plt.xlabel('Выборочные средние')
plt.ylabel('Относительная частота')
plt.title('Гистограмма выборочных средних')
plt.legend()
plt.show()

# 3. Выравнивание статистического ряда
mu = np.mean(sample_means)
sigma = np.std(sample_means)

# Построение кривой Гаусса
x = np.linspace(min_mean, max_mean, 36)
y = stats.norm.pdf(x, mu, sigma)

plt.plot(x, y, 'r-', label='Кривая Гаусса')
plt.hist(sample_means, bins=bins, density=True, alpha=0.5, color='blue', label='Гистограмма')
plt.xlabel('Выборочные средние')
plt.ylabel('Относительная частота')
plt.title('Гистограмма выборочных средних и кривая Гаусса')
plt.legend()
plt.show()

# 4. Доверительный интервал
sample = samples[0]  # использование первой выборки
#mean_sample = np.mean(ages)
mean_sample=np.mean(sample)
#std_sample = np.std(ages, ddof=1)
std_sample = np.std(sample, ddof=1) # исправленное среднее кв. откл.
confidence_level = 0.95
alpha = 1 - confidence_level

# Вычисление доверительного интервала
#n_sample = len(ages)
n_sample = len(sample)
t_critical = stats.t.ppf(1 - alpha / 2, n_sample - 1)
margin_of_error = t_critical * (std_sample / np.sqrt(n_sample))

ci_lower = mean_sample - margin_of_error
ci_upper = mean_sample + margin_of_error

print(f'Доверительный интервал для математического ожидания: ({ci_lower:.2f}, {ci_upper:.2f})')
