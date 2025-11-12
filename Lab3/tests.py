import ctypes
import time
import csv
import os
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

THREADS_NUMS = 40
SEED = 11
ARRAY_SIZE = 10 ** 6
ARRAY_BORDER = 10 ** 6

np.random.seed(SEED)

# Определение реализаций сортировки
IMPLEMENTATIONS = {
    'ParallelShellSort': './build/libparallelShellSort.so', 
    'ThreadsShellSort': './build/libthreadsShellSort.so',
    'ThreadsStaticShellSort': './build/libthreadsShellSort.so'
    # 'HybridShellSort': './build/libhybridShellSort.so'
}

# Только dynamic schedule
SCHEDULES = ['dynamic, 4096']

def is_sorted_correctly(array, original_array=None):
    """Проверяет, что массив отсортирован корректно и содержит те же элементы"""
    if not np.all(array[:-1] <= array[1:]):
        return False
    
    if original_array is not None:
        return np.array_equal(np.sort(original_array), array)
    
    return True

def mean_absolute_deviation(data):
    """Вычисляет среднее абсолютное отклонение"""
    return np.mean(np.abs(data - np.mean(data)))

def load_library(lib_path):
    """Загрузка библиотеки и настройка типов для сортировки"""
    lib = ctypes.CDLL(lib_path)
    lib.shellSort.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_size_t,
        ctypes.c_size_t
    ]
    lib.shellSort.restype = None
    return lib

def measure_performance_for_schedule(implementation: str, schedule: str) -> Tuple[Dict[int, float], Dict[int, float], Dict[int, float], Dict[int, float], Dict[int, float], Dict[int, float], List[Dict]]:
    """
    Измеряет производительность для конкретной реализации сортировки и типа schedule
    """
    # Установка переменной окружения для schedule
    
    lib_path = IMPLEMENTATIONS[implementation]
    lib = load_library(lib_path)
    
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
        print(f"Реализация: {implementation}, Schedule: {schedule}, Попытка {attempt+1}/{attempts}")

        # Генерация тестового массива
        original_array = np.random.randint(-ARRAY_BORDER, ARRAY_BORDER, size=size, dtype=np.int32)
        
        # Контрольная проверка с помощью numpy для сравнения
        expected_sorted = np.sort(original_array.copy())

        # Измеряем время для всех потоков
        attempt_times = {}
        for threads in threads_range:
            
            # Создаем копию для сортировки
            array_to_sort = original_array.copy()
            array_ptr = array_to_sort.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

            start_time = time.time()
            lib.shellSort(array_ptr, size, threads)
            end_time = time.time()

            # Проверка корректности сортировки
            if not is_sorted_correctly(array_to_sort, original_array):
                print(f"Ошибка в реализации {implementation}, schedule {schedule}: массив не отсортирован корректно")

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
                'implementation': implementation,
                'schedule': schedule,
                'attempt': attempt + 1,
                'threads': threads,
                'time': attempt_times[threads],
                'speedup': speedup,
                'efficiency': efficiency
            })

    # Статистическая обработка результатов с использованием MAD
    avg_times = {}
    mad_times = {}
    avg_speedups = {}
    mad_speedups = {}
    avg_efficiencies = {}
    mad_efficiencies = {}

    for threads in threads_range:
        avg_times[threads] = np.mean(time_results[threads])
        mad_times[threads] = mean_absolute_deviation(time_results[threads])
        avg_speedups[threads] = np.mean(speedup_results[threads])
        mad_speedups[threads] = mean_absolute_deviation(speedup_results[threads])
        avg_efficiencies[threads] = np.mean(efficiency_results[threads])
        mad_efficiencies[threads] = mean_absolute_deviation(efficiency_results[threads])

    return (avg_times, mad_times, avg_speedups, mad_speedups,
            avg_efficiencies, mad_efficiencies, raw_data)

def save_to_csv(all_results: Dict, raw_data: List[Dict]):
    """
    Сохранение всех результатов в CSV файлы
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = Path(f"./tables/{timestamp}")
    directory.mkdir(parents=True, exist_ok=True)

    summary_filename = directory / "all_sorts_performance.csv"
    raw_filename = directory / "all_sorts_raw_data.csv"

    # Сохраняем сводные данные
    with open(summary_filename, 'w', newline='') as csvfile:
        fieldnames = ['implementation', 'schedule', 'threads', 'avg_time', 'mad_time', 
                     'avg_speedup', 'mad_speedup', 'avg_efficiency', 'mad_efficiency']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for (impl, schedule), results in all_results.items():
            avg_times, mad_times, avg_speedups, mad_speedups, avg_efficiencies, mad_efficiencies, _ = results
            for threads in range(1, THREADS_NUMS + 1):
                writer.writerow({
                    'implementation': impl,
                    'schedule': schedule,
                    'threads': threads,
                    'avg_time': avg_times[threads],
                    'mad_time': mad_times[threads],
                    'avg_speedup': avg_speedups[threads],
                    'mad_speedup': mad_speedups[threads],
                    'avg_efficiency': avg_efficiencies[threads],
                    'mad_efficiency': mad_efficiencies[threads]
                })

    # Сохраняем сырые данные
    with open(raw_filename, 'w', newline='') as csvfile:
        fieldnames = ['implementation', 'schedule', 'attempt', 'threads', 'time', 'speedup', 'efficiency']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for data in raw_data:
            writer.writerow(data)

    print(f"\nСводные данные сохранены в файл: {summary_filename}")
    print(f"Сырые данные сохранены в файл: {raw_filename}")

def plot_execution_time_comparison(all_results: Dict):
    """
    Создает график сравнения времени выполнения для двух реализаций
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = Path(f"./images/{timestamp}")
    directory.mkdir(parents=True, exist_ok=True)

    threads_list = list(range(1, THREADS_NUMS + 1))
    
    # Создаем график сравнения времени выполнения
    plt.figure(figsize=(12, 8))
    
    # Цвета для разных реализаций
    colors = {'ParallelShellSort': 'blue', 'ThreadsShellSort': 'red', 'ThreadsStaticShellSort': 'green'}
    markers = {'ParallelShellSort': 'o', 'ThreadsShellSort': 's', 'ThreadsStaticShellSort': 's'}
    linestyles = {'ParallelShellSort': '-', 'ThreadsShellSort': '--', 'ThreadsStaticShellSort': '--'}
    
    for implementation in IMPLEMENTATIONS.keys():
        for schedule in SCHEDULES:
            if (implementation, schedule) in all_results:
                avg_times, mad_times, _, _, _, _, _ = all_results[(implementation, schedule)]
                times_list = [avg_times[t] for t in threads_list]
                mad_list = [mad_times[t] for t in threads_list]
                
                plt.errorbar(threads_list, times_list, yerr=mad_list,
                           label=f'{implementation}', 
                           color=colors[implementation],
                           marker=markers[implementation],
                           linestyle=linestyles[implementation],
                           capsize=4, capthick=1, linewidth=2, markersize=6)
    
    plt.xlabel('Количество потоков', fontsize=12)
    plt.ylabel('Время выполнения (сек)', fontsize=12)
    plt.title('Сравнение времени выполнения: ParallelShellSort vs HybridShellSort', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Улучшаем внешний вид графика
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    
    # Сохраняем график
    plt.savefig(directory / "execution_time_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nГрафик сравнения времени выполнения сохранен в: {directory / 'execution_time_comparison.png'}")

def plot_comparison_graphs(all_results: Dict):
    """
    Построение сравнительных графиков для всех реализаций сортировки
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = Path(f"./images/{timestamp}")
    directory.mkdir(parents=True, exist_ok=True)

    threads_list = list(range(1, THREADS_NUMS + 1))
    
    # Стиль для dynamic schedule
    schedule_style = {'color': 'red', 'marker': 's', 'linestyle': '--'}
    
    # Построение графиков для каждой реализации
    for implementation in IMPLEMENTATIONS.keys():
        # График времени выполнения
        plt.figure(figsize=(12, 8))
        for schedule in SCHEDULES:
            if (implementation, schedule) in all_results:
                avg_times, mad_times, _, _, _, _, _ = all_results[(implementation, schedule)]
                times_list = [avg_times[t] for t in threads_list]
                mad_list = [mad_times[t] for t in threads_list]
                
                plt.errorbar(threads_list, times_list, yerr=mad_list,
                           label=f'{schedule}', **schedule_style, capsize=4, capthick=1)
        
        plt.xlabel('Количество потоков')
        plt.ylabel('Время выполнения (сек)')
        plt.title(f'Время выполнения сортировки: {implementation}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(directory / f"execution_time_{implementation}.png", dpi=300, bbox_inches='tight')
        plt.close()

        # График ускорения
        plt.figure(figsize=(12, 8))
        for schedule in SCHEDULES:
            if (implementation, schedule) in all_results:
                _, _, avg_speedups, mad_speedups, _, _, _ = all_results[(implementation, schedule)]
                speedups_list = [avg_speedups[t] for t in threads_list]
                mad_list = [mad_speedups[t] for t in threads_list]
                
                plt.errorbar(threads_list, speedups_list, yerr=mad_list,
                           label=f'{schedule}', **schedule_style, capsize=4, capthick=1)
        
        # Идеальное линейное ускорение
        plt.plot(threads_list, threads_list, 'k--', 
                 label='Идеальное линейное ускорение', alpha=0.7, linewidth=2)
        
        plt.xlabel('Количество потоков')
        plt.ylabel('Ускорение')
        plt.title(f'Ускорение сортировки: {implementation}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(directory / f"speedup_{implementation}.png", dpi=300, bbox_inches='tight')
        plt.close()

        # График эффективности
        plt.figure(figsize=(12, 8))
        for schedule in SCHEDULES:
            if (implementation, schedule) in all_results:
                _, _, _, _, avg_efficiencies, mad_efficiencies, _ = all_results[(implementation, schedule)]
                efficiencies_list = [avg_efficiencies[t] for t in threads_list]
                mad_list = [mad_efficiencies[t] for t in threads_list]
                
                plt.errorbar(threads_list, efficiencies_list, yerr=mad_list,
                           label=f'{schedule}', **schedule_style, capsize=4, capthick=1)
        
        # Идеальная эффективность (100%)
        plt.axhline(y=100, color='k', linestyle='--', 
                    label='Идеальная эффективность', alpha=0.7, linewidth=2)
        
        plt.xlabel('Количество потоков')
        plt.ylabel('Эффективность (%)')
        plt.title(f'Эффективность сортировки: {implementation}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(directory / f"efficiency_{implementation}.png", dpi=300, bbox_inches='tight')
        plt.close()

    print(f"\nВсе графики сохранены в директории: {directory}")

def print_results_table(all_results: Dict):
    """
    Вывод сводной таблицы результатов
    """
    print("\n" + "="*100)
    print("СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ СОРТИРОВКИ")
    print("="*100)
    
    for implementation in IMPLEMENTATIONS.keys():
        print(f"\nРеализация: {implementation}")
        print("-" * 80)
        header = "Schedule | Потоки | Время (сек) ± MAD | Ускорение ± MAD | Эффективность (%) ± MAD"
        print(header)
        print("-" * 80)
        
        for schedule in SCHEDULES:
            if (implementation, schedule) in all_results:
                avg_times, mad_times, avg_speedups, mad_speedups, avg_efficiencies, mad_efficiencies, _ = all_results[(implementation, schedule)]
                
                for threads in [1, 10, 20, 30, 40]:
                    row = f"{schedule:13} | {threads:6} |   {avg_times[threads]:6.4f} ± {mad_times[threads]:6.4f}   | " \
                          f"{avg_speedups[threads]:8.2f} ± {mad_speedups[threads]:5.2f}  | " \
                          f"{avg_efficiencies[threads]:15.1f} ± {mad_efficiencies[threads]:5.1f}"
                    print(row)
                print("-" * 80)

def main():
    """
    Основная функция тестирования сортировок
    """
    print("Начало тестирования параллельных реализаций ShellSort с dynamic schedule...")
    print(f"Тестируемые реализации: {list(IMPLEMENTATIONS.keys())}")
    print(f"Тестируемые schedule: {SCHEDULES}")
    print(f"Диапазон потоков: 1-{THREADS_NUMS}")
    print(f"Размер массива: {ARRAY_SIZE:,}")
    print(f"Границы значений массива: ±{ARRAY_BORDER:,}")
    
    all_results = {}
    all_raw_data = []
    
    # Тестирование всех комбинаций реализаций и schedule
    for implementation in IMPLEMENTATIONS.keys():
        for schedule in SCHEDULES:
            print(f"\nТестирование: {implementation} с schedule={schedule}")
            print("-" * 50)
            
            try:
                results = measure_performance_for_schedule(implementation, schedule)
                all_results[(implementation, schedule)] = results
                
                # Добавляем сырые данные
                _, _, _, _, _, _, raw_data = results
                all_raw_data.extend(raw_data)
                
            except Exception as e:
                print(f"Ошибка при тестировании {implementation} с {schedule}: {e}")
    
    # Сохранение результатов
    save_to_csv(all_results, all_raw_data)
    
    # Построение графиков сравнения времени выполнения
    plot_execution_time_comparison(all_results)
    
    # Построение остальных графиков
    plot_comparison_graphs(all_results)
    
    # Вывод таблицы результатов
    print_results_table(all_results)
    
    print("\nТестирование завершено!")

if __name__ == "__main__":
    main()