import ctypes
import time
import csv
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

THREADS_NUMS = 40
SEED = 11
MIN_S, REAL_S = 0.01, 0.2
ARRAY_SIZE = 10 ** 7 + 2 * (10 ** 6) 
ARRAY_BORDER = 10 ** 6

np.random.seed(SEED)

# Загрузка библиотеки
lib = ctypes.CDLL('./build/libmaxArray.so')

# Определение типов аргументов и возвращаемого значения
lib.maxArray.argtypes = [
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_size_t,
    ctypes.c_int
]
lib.maxArray.restype = ctypes.c_int


def measure_performance() -> Tuple[Dict[int, float],
                                   Dict[int, float],
                                   Dict[int, float],
                                   Dict[int, float],
                                   Dict[int, float],
                                   Dict[int, float],
                                   List[Dict]]:
    """
    Измеряет производительность для разного количества потоков

    Returns:
        avg_times: среднее время выполнения для каждого количества потоков
        std_times: стандартное отклонение времени выполнения
        speedups: ускорение для каждого количества потоков
        std_speedups: стандартное отклонение ускорения
        efficiencies: эффективность для каждого количества потоков
        std_efficiencies: стандартное отклонение эффективности
        raw_data: сырые данные всех измерений
    """
    size = ARRAY_SIZE
    attempts = 10
    threads_range = range(1, THREADS_NUMS + 1)

    # Результаты измерений
    time_results = {threads: [] for threads in threads_range}
    speedup_results = {threads: [] for threads in threads_range}
    efficiency_results = {threads: [] for threads in threads_range}
    raw_data = []

    # Измерение времени для каждого количества потоков
    for attempt in range(attempts):
        print(f"Попытка {attempt+1}/{attempts}")

        # Генерация тестового массива (одинакового для всех измерений)
        array = np.random.randint(-ARRAY_BORDER, ARRAY_BORDER, size=size, dtype=np.int32)
        array_ptr = array.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

        # Контрольная проверка с помощью numpy
        expected_max = np.max(array)

        # Сначала измеряем время для всех потоков
        attempt_times = {}
        for threads in threads_range:
            start_time = time.time()
            result = lib.maxArray(array_ptr, size, threads)
            end_time = time.time()

            # Проверка корректности
            if result != expected_max:
                print(f"Ошибка: ожидалось {expected_max}, получено {result}")

            attempt_times[threads] = end_time - start_time

        # Вычисляем ускорение и эффективность для этой попытки
        t1 = attempt_times[1]
        for threads in threads_range:
            time_results[threads].append(attempt_times[threads])
            speedup = t1 / attempt_times[threads]
            efficiency = speedup / threads * 100

            speedup_results[threads].append(speedup)
            efficiency_results[threads].append(efficiency)

            # Сохраняем сырые данные
            raw_data.append({
                'attempt': attempt + 1,
                'threads': threads,
                'time': attempt_times[threads],
                'speedup': speedup,
                'efficiency': efficiency
            })

    # Статистическая обработка результатов
    avg_times = {}
    std_times = {}
    avg_speedups = {}
    std_speedups = {}
    avg_efficiencies = {}
    std_efficiencies = {}

    for threads in threads_range:
        avg_times[threads] = np.mean(time_results[threads])
        std_times[threads] = np.std(time_results[threads])
        avg_speedups[threads] = np.mean(speedup_results[threads])
        std_speedups[threads] = np.std(speedup_results[threads])
        avg_efficiencies[threads] = np.mean(efficiency_results[threads])
        std_efficiencies[threads] = np.std(efficiency_results[threads])

    return (avg_times, std_times, avg_speedups, std_speedups,
            avg_efficiencies, std_efficiencies, raw_data)


def calculate_theoretical_metrics(threads_range: range,
                                  serial_fractions: List[float] = [0.01, 0.2]):
    """
    Расчет теоретического ускорения и эффективности по закону Амдала для
    разных долей последовательной части

    Args:
        threads_range: диапазон количества потоков
        serial_fractions: список долей последовательной части программы

    Returns:
        theoretical_speedups: теоретическое ускорение для каждого
        количества потоков и каждой доли
        theoretical_efficiencies: теоретическая эффективность для
        каждого количества потоков и каждой доли
    """
    theoretical_speedups = {}
    theoretical_efficiencies = {}

    for s in serial_fractions:
        speedups = {}
        efficiencies = {}

        for threads in threads_range:
            # Закон Амдала: S = 1 / (s + (1-s)/p)
            speedup = 1 / (s + (1 - s) / threads)
            speedups[threads] = speedup

            # Теоретическая эффективность: E = S/p * 100%
            efficiency = speedup / threads * 100
            efficiencies[threads] = efficiency

        theoretical_speedups[s] = speedups
        theoretical_efficiencies[s] = efficiencies

    return theoretical_speedups, theoretical_efficiencies


def save_to_csv(threads_range: range,
                avg_times: Dict[int, float],
                std_times: Dict[int, float],
                avg_speedups: Dict[int, float],
                std_speedups: Dict[int, float],
                avg_efficiencies: Dict[int, float],
                std_efficiencies: Dict[int, float],
                theoretical_speedups: Dict[float, Dict[int, float]],
                theoretical_efficiencies: Dict[float, Dict[int, float]],
                raw_data: List[Dict]):
    """
    Сохранение результатов в CSV файлы
    """
    # Создаем имя файла с временной меткой
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    directory = Path(f"./tables/{timestamp}")
    directory.mkdir(parents=True)

    summary_filename = directory / "parallel_performance_summary.csv"
    raw_filename = directory / "parallel_performance_raw_data.csv"

    # Сохраняем сводные данные
    with open(summary_filename, 'w', newline='') as csvfile:
        fieldnames = ['threads',
                      'avg_time',
                      'std_time',
                      'avg_speedup',
                      'std_speedup',
                      'avg_efficiency',
                      'std_efficiency']

        # Добавляем столбцы для теоретических значений
        for s in theoretical_speedups.keys():
            fieldnames.extend([f'theoretical_speedup_s_{s}',
                               f'theoretical_efficiency_s_{s}',
                               f'speedup_deviation_s_{s}',
                               f'efficiency_deviation_s_{s}'])

        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for threads in threads_range:
            row_data = {
                'threads': threads,
                'avg_time': avg_times[threads],
                'std_time': std_times[threads],
                'avg_speedup': avg_speedups[threads],
                'std_speedup': std_speedups[threads],
                'avg_efficiency': avg_efficiencies[threads],
                'std_efficiency': std_efficiencies[threads]
            }

            # Добавляем теоретические значения и отклонения
            for s in theoretical_speedups.keys():
                speedup_dev = (avg_speedups[threads] - theoretical_speedups[s]
                               [threads]) / theoretical_speedups[s][threads] * 100
                efficiency_dev = (avg_efficiencies[threads] - theoretical_efficiencies[s]
                                  [threads]) / theoretical_efficiencies[s][threads] * 100

                row_data[f'theoretical_speedup_s_{s}'] = theoretical_speedups[s][threads]
                row_data[f'theoretical_efficiency_s_{s}'] = theoretical_efficiencies[s][threads]
                row_data[f'speedup_deviation_s_{s}'] = speedup_dev
                row_data[f'efficiency_deviation_s_{s}'] = efficiency_dev

            writer.writerow(row_data)

    # Сохраняем сырые данные
    with open(raw_filename, 'w', newline='') as csvfile:
        fieldnames = ['attempt', 'threads', 'time', 'speedup', 'efficiency']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for data in raw_data:
            writer.writerow(data)

    print(f"\nСводные данные сохранены в файл: {summary_filename}")
    print(f"Сырые данные сохранены в файл: {raw_filename}")


def plot_and_save_individual_graphs(threads_range: range,
                                    avg_times: Dict[int, float],
                                    std_times: Dict[int, float],
                                    avg_speedups: Dict[int, float],
                                    std_speedups: Dict[int, float],
                                    avg_efficiencies: Dict[int, float],
                                    std_efficiencies: Dict[int, float],
                                    theoretical_speedups: Dict[float, Dict[int, float]],
                                    theoretical_efficiencies: Dict[float, Dict[int, float]]):
    """
    Построение и сохранение каждого графика в отдельный файл
    """
    # Подготовка данных для графиков
    threads_list = list(threads_range)
    avg_times_list = [avg_times[t] for t in threads_list]
    std_times_list = [std_times[t] for t in threads_list]
    avg_speedups_list = [avg_speedups[t] for t in threads_list]
    std_speedups_list = [std_speedups[t] for t in threads_list]
    avg_efficiencies_list = [avg_efficiencies[t] for t in threads_list]
    std_efficiencies_list = [std_efficiencies[t] for t in threads_list]

    # Создаем временную метку для имен файлов
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    directory = Path(f"./images/{timestamp}")
    directory.mkdir(parents=True)

    # График 1: Время выполнения с погрешностями
    plt.figure(figsize=(10, 6))
    plt.errorbar(threads_list, avg_times_list, yerr=std_times_list,
                 fmt='o-', linewidth=2, markersize=8, capsize=5, capthick=2)
    plt.xlabel('Количество потоков')
    plt.ylabel('Время выполнения (сек)')
    plt.title('Зависимость времени выполнения от количества потоков')
    plt.grid(True)
    plt.savefig(directory / "execution_time.png", dpi=300)
    plt.close()

    # График 2: Ускорение с погрешностями и теоретическими кривыми
    plt.figure(figsize=(10, 6))
    plt.errorbar(threads_list,
                 avg_speedups_list,
                 yerr=std_speedups_list,
                 fmt='o-',
                 linewidth=2,
                 markersize=8,
                 capsize=5,
                 capthick=2,
                 label='Экспериментальное')

    # Добавляем теоретические кривые для разных значений s
    colors = ['green', 'red', 'purple', 'orange']
    for i, (s, speedups) in enumerate(theoretical_speedups.items()):
        theoretical_speedups_list = [speedups[t] for t in threads_list]
        plt.plot(threads_list, theoretical_speedups_list, '--', linewidth=2,
                 color=colors[i % len(colors)], label=f'Теоретическое (s={s})')

    plt.plot(threads_list, threads_list, ':',
             linewidth=1, label='Идеальное линейное')
    plt.xlabel('Количество потоков')
    plt.ylabel('Ускорение')
    plt.title('Сравнение экспериментального и теоретического ускорения')
    plt.legend()
    plt.grid(True)
    plt.savefig(directory / "speedup_comparison.png", dpi=300)
    plt.close()

    # График 3: Эффективность с погрешностями и теоретическими кривыми
    plt.figure(figsize=(10, 6))
    plt.errorbar(threads_list,
                 avg_efficiencies_list,
                 yerr=std_efficiencies_list,
                 fmt='o-',
                 linewidth=2,
                 markersize=8,
                 capsize=5,
                 capthick=2,
                 label='Экспериментальная')

    # Добавляем теоретические кривые для разных значений s
    for i, (s, efficiencies) in enumerate(theoretical_efficiencies.items()):
        theoretical_efficiencies_list = [efficiencies[t] for t in threads_list]
        plt.plot(threads_list, theoretical_efficiencies_list, '--', linewidth=2,
                 color=colors[i % len(colors)], label=f'Теоретическая (s={s})')

    plt.xlabel('Количество потоков')
    plt.ylabel('Эффективность (%)')
    plt.title('Сравнение экспериментальной и теоретической эффективности')
    plt.legend()
    plt.grid(True)
    plt.savefig(directory / "efficiency_comparison.png", dpi=300)
    plt.close()

    # График 4: Отклонение от теоретических значений для разных s
    plt.figure(figsize=(10, 6))

    width = 0.8 / len(theoretical_speedups)
    x = np.arange(len(threads_list))

    for i, s in enumerate(theoretical_speedups.keys()):
        speedup_deviation = []
        efficiency_deviation = []

        for threads in threads_range:
            speedup_dev = (avg_speedups[threads] - theoretical_speedups[s]
                           [threads]) / theoretical_speedups[s][threads] * 100
            efficiency_dev = (avg_efficiencies[threads] - theoretical_efficiencies[s]
                              [threads]) / theoretical_efficiencies[s][threads] * 100

            speedup_deviation.append(speedup_dev)
            efficiency_deviation.append(efficiency_dev)

        # Создаем смещение для группировки столбцов
        offset = width * i - width * (len(theoretical_speedups) - 1) / 2

        plt.bar(x + offset, speedup_deviation, width,
                label=f'Отклонение ускорения (s={s})')
        plt.bar(x + offset + width/2, efficiency_deviation,
                width, label=f'Отклонение эффективности (s={s})')

    plt.xlabel('Количество потоков')
    plt.ylabel('Отклонение от теории (%)')
    plt.title('Отклонение экспериментальных показателей от теоретических')
    plt.xticks(x, threads_list)
    plt.legend()
    plt.grid(True)
    plt.savefig(directory / "deviation_from_theory.png", dpi=300)
    plt.close()

    print(f"\nГрафики сохранены в отдельные файлы:")
    print(f"1. execution_time.png")
    print(f"2. speedup_comparison.png")
    print(f"3. efficiency_comparison.png")
    print(f"4. deviation_from_theory.png")

    # Вывод таблицы результатов с погрешностями и отклонениями
    print("\nРезультаты измерений с погрешностями и отклонениями:")
    header = "Потоки | Время (сек) ± погр. | Ускорение ± погр. | Эффективность (%) ± погр."
    for s in theoretical_speedups.keys():
        header += f" | Откл. ускор. s={s} (%) | Откл. эффект. s={s} (%)"
    print(header)

    separator = "-------|---------------------|-------------------|---------------------------"
    for _ in theoretical_speedups.keys():
        separator += "|----------------------|----------------------"
    print(separator)

    for threads in threads_range:
        row = f"{threads:6} |   {avg_times[threads]:6.4f} ± {std_times[threads]:6.4f}   | " \
            f"{avg_speedups[threads]:8.2f} ± {std_speedups[threads]:5.2f}  | " \
            f"{avg_efficiencies[threads]:15.1f} ± {std_efficiencies[threads]:5.1f}  "

        for s in theoretical_speedups.keys():
            speedup_dev = (avg_speedups[threads] - theoretical_speedups[s]
                           [threads]) / theoretical_speedups[s][threads] * 100
            efficiency_dev = (avg_efficiencies[threads] - theoretical_efficiencies[s]
                              [threads]) / theoretical_efficiencies[s][threads] * 100

            row += f" | {speedup_dev:20.1f} | {efficiency_dev:20.1f}"

        print(row)


def main():
    # Измерение производительности
    print("Измерение производительности...")
    results = measure_performance()
    avg_times, std_times, avg_speedups, std_speedups, avg_efficiencies, std_efficiencies, raw_data = results

    # Расчет теоретического ускорения и эффективности для разных долей
    # последовательной части
    threads_range = range(1, THREADS_NUMS + 1)
    theoretical_speedups, theoretical_efficiencies = calculate_theoretical_metrics(
        threads_range, [MIN_S, REAL_S])

    # Сохранение результатов в CSV
    save_to_csv(threads_range,
                avg_times,
                std_times,
                avg_speedups,
                std_speedups,
                avg_efficiencies,
                std_efficiencies,
                theoretical_speedups,
                theoretical_efficiencies,
                raw_data)

    # Построение и сохранение графиков
    plot_and_save_individual_graphs(threads_range,
                                    avg_times,
                                    std_times,
                                    avg_speedups,
                                    std_speedups,
                                    avg_efficiencies,
                                    std_efficiencies,
                                    theoretical_speedups,
                                    theoretical_efficiencies)


if __name__ == "__main__":
    main()
