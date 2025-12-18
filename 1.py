import math
import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt

file_path = 'Москва_2021.txt'
with open(file_path, 'r') as file:
    ages = [int(line.strip()) for line in file]

print("Статистический ряд распределения")
age_distribution = pd.Series(ages).value_counts().sort_index()
print(age_distribution)

plt.figure(figsize=(10, 6))
plt.plot(age_distribution.index, age_distribution.values, linestyle='-', color='black')
plt.xlabel('Вариантта')
plt.ylabel('Частота')
plt.title("Полигон частот")
plt.grid(True)
plt.show()

def sred(data):
    return sum(data) / len(data)

def disp(data, mean_value):
    return sum((x - mean_value) ** 2 for x in data) / len(data)

def otklon(variance_value):
    return math.sqrt(variance_value)

def coefficient_of_variation(mean_value, std_dev):
    return (std_dev / mean_value) * 100 if mean_value != 0 else float('inf')

def moda(data):
    counts = Counter(data)
    max_count = max(counts.values())
    modes = [k for k, v in counts.items() if v == max_count]
    return modes, max_count

def median(data):
    sorted_data = sorted(data)
    n = len(sorted_data)
    mid = n // 2
    if n % 2 == 0:
        return (sorted_data[mid - 1] + sorted_data[mid]) / 2
    else:
        return sorted_data[mid]

def min_max_range(data):
    return min(data), max(data), max(data) - min(data)

def assim(data, mean_value, std_dev):
    n = len(data)
    if std_dev == 0:
        return 0
    skew = sum((x - mean_value) ** 3 for x in data) / (n * (std_dev ** 3))
    return skew

def excess(data, mean_value, std_dev):
    n = len(data)
    if std_dev == 0:
        return 0
    kurt = sum((x - mean_value) ** 4 for x in data) / (n * (std_dev ** 4))
    return kurt - 3


mean_value = sred(ages)
variance_value = disp(ages, mean_value)
sigma = otklon(variance_value)
cv = coefficient_of_variation(mean_value, sigma)
mode_values, mode_frequency = moda(ages)
median_value = median(ages)
min_val, max_val, data_range = min_max_range(ages)
assim_value = assim(ages, mean_value, sigma)
excess_value = excess(ages, mean_value, sigma)

print(f"Среднее: {mean_value:.2f}")
print(f"Дисперсия: {variance_value:.2f}")
print(f"Среднее квадратическое отклонение: {sigma:.2f}")
print(f"Коэффициент вариации: {cv:.2f}%")
print(f"Мода: {mode_values} (частота: {mode_frequency})")
print(f"Медиана: {median_value:.2f}")
print(f"Минимальное значение: {min_val:.2f}")
print(f"Максимальное значение: {max_val:.2f}")
print(f"Размах: {data_range:.2f}")
print(f"Асимметрия: {assim_value:.2f}")
print(f"Эксцесс: {excess_value:.2f}")


def sigma_percentages(data, mean_value, std_dev):
    lower_bound_1_sigma = mean_value - std_dev
    upper_bound_1_sigma = mean_value + std_dev
    lower_bound_2_sigma = mean_value - 2 * std_dev
    upper_bound_2_sigma = mean_value + 2 * std_dev
    lower_bound_3_sigma = mean_value - 3 * std_dev
    upper_bound_3_sigma = mean_value + 3 * std_dev

    count_within_1_sigma = sum(1 for x in data if lower_bound_1_sigma <= x <= upper_bound_1_sigma)
    count_within_2_sigma = sum(1 for x in data if lower_bound_2_sigma <= x <= upper_bound_2_sigma)
    count_within_3_sigma = sum(1 for x in data if lower_bound_3_sigma <= x <= upper_bound_3_sigma)

    percent_within_1_sigma = count_within_1_sigma / len(data) * 100
    percent_within_2_sigma = count_within_2_sigma / len(data) * 100
    percent_within_3_sigma = count_within_3_sigma / len(data) * 100
    return percent_within_1_sigma, percent_within_2_sigma, percent_within_3_sigma

print()
percent_sigmas_one, percent_sigmas_two, percent_sigmas_three = sigma_percentages(ages, mean_value, sigma)

if (percent_sigmas_one >= 68.27) & (percent_sigmas_two >= 95.45) & (percent_sigmas_three >= 99.73):
    print("Правило трех сигм выполняется.\n")
else:
    print("Правило трех сигм не выполняется.\n")

print("1 сигма: ", percent_sigmas_one, "%\n", "2 сигмы: ", percent_sigmas_two, "%\n","3 сигмы: ", percent_sigmas_three, "%")
def stat_function(data):
    series = pd.Series(data)
    age_distribution = series.value_counts().sort_index()
    cumulative_distribution = age_distribution.cumsum()
    cumulative_distribution_normalized = cumulative_distribution / cumulative_distribution.iloc[-1]
    plt.figure(figsize=(12, 6))
    plt.step(cumulative_distribution.index, cumulative_distribution_normalized, where='post', color='black', linestyle='-')
    plt.xlabel('Возраст')
    plt.ylabel('Накопленная частота')
    plt.title("Статистическая функция распределения с использованием накопленных частот")
    plt.grid(True)
    plt.show()

stat_function(ages)