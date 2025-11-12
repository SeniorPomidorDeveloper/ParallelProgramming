import ctypes
import time
import csv
import os
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime
import math

import numpy as np
import matplotlib.pyplot as plt

THREADS_NUMS = 16
SEED = 11
BASE_SIZE = 10 ** 5

np.random.seed(SEED)

# Определение реализаций сортировки
IMPLEMENTATIONS = {
    'ShellSort': './build/libshellSort.so', 
    'ParallelShellSort': './build/libparallelShellSort.so', 
    'HybridShellSort': './build/libhybridShellSort.so'
}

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

def is_sorted_correctly(array, original_array=None):
    """Проверяет, что массив отсортирован корректно"""
    if not np.all(array[:-1] <= array[1:]):
        return False
    
    if original_array is not None:
        return np.array_equal(np.sort(original_array), array)
    
    return True

def measure_sorting_time(lib, array):
    """Измеряет время сортировки массива"""
    array_copy = array.copy()
    array_ptr = array_copy.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    
    start_time = time.time()
    lib.shellSort(array_ptr, len(array_copy), THREADS_NUMS)
    end_time = time.time()
    
    # Проверка корректности
    if not is_sorted_correctly(array_copy, array):
        print("Ошибка: массив не отсортирован корректно")
    
    return end_time - start_time

def generate_partially_sorted_array(size, sorted_ratio):
    """
    Генерирует частично отсортированный массив
    
    Args:
        size: размер массива
        sorted_ratio: степень отсортированности (0.0 - случайный, 1.0 - полностью отсортированный)
    """
    # Создаем отсортированный массив
    array = np.sort(np.random.randint(-10**6, 10**6, size=size, dtype=np.int32))
    
    if sorted_ratio < 1.0:
        # Количество элементов для перемешивания
        shuffle_count = int(size * (1 - sorted_ratio))
        
        # Выбираем случайные индексы для перемешивания
        indices_to_shuffle = np.random.choice(size, size=shuffle_count, replace=False)
        
        # Заменяем выбранные элементы случайными значениями
        array[indices_to_shuffle] = np.random.randint(-10**6, 10**6, size=shuffle_count, dtype=np.int32)
    
    return array

def generate_array_with_duplicates(size, duplicate_ratio):
    """
    Генерирует массив с заданным процентом повторяющихся элементов
    
    Args:
        size: размер массива
        duplicate_ratio: процент повторяющихся элементов (0.0 - все уникальные, 1.0 - все одинаковые)
    """
    if duplicate_ratio == 0.0:
        # Все элементы уникальны
        return np.random.randint(-10**6, 10**6, size=size, dtype=np.int32)
    elif duplicate_ratio == 1.0:
        # Все элементы одинаковы
        value = np.random.randint(-10**6, 10**6)
        return np.full(size, value, dtype=np.int32)
    else:
        # Часть элементов повторяется
        unique_count = max(1, int(size * (1 - duplicate_ratio)))
        duplicate_value = np.random.randint(-10**6, 10**6)
        
        # Создаем массив с уникальными элементами
        unique_elements = np.random.randint(-10**6, 10**6, size=unique_count, dtype=np.int32)
        
        # Заполняем оставшуюся часть повторяющимся значением
        duplicate_count = size - unique_count
        array = np.concatenate([unique_elements, np.full(duplicate_count, duplicate_value, dtype=np.int32)])
        
        # Перемешиваем массив
        np.random.shuffle(array)
        
        return array

def experiment_sortedness(lib, implementation_name):
    """
    Эксперимент: зависимость времени от степени отсортированности
    """
    print(f"Эксперимент: степень отсортированности ({implementation_name})")
    
    sizes = [BASE_SIZE // 10, BASE_SIZE, BASE_SIZE * 10]
    sortedness_levels = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
    results = []
    
    for size in sizes:
        for sorted_ratio in sortedness_levels:
            times = []
            for attempt in range(3):  # 3 попытки для усреднения
                array = generate_partially_sorted_array(size, sorted_ratio)
                time_taken = measure_sorting_time(lib, array)
                times.append(time_taken)
            
            avg_time = np.mean(times)
            results.append({
                'implementation': implementation_name,
                'size': size,
                'sortedness': sorted_ratio,
                'time': avg_time
            })
            print(f"  Размер: {size}, Отсортированность: {sorted_ratio:.2f}, Время: {avg_time:.4f} сек")
    
    return results

def experiment_array_size(lib, implementation_name):
    """
    Эксперимент: зависимость времени от размера массива
    """
    print(f"Эксперимент: размер массива ({implementation_name})")
    
    # Размеры массивов в логарифмической шкале
    sizes = [10**i for i in range(1, 7)]  # от 10^1 до 10^6
    results = []
    
    for size in sizes:
        if size > 10**6:  # Для больших размеров делаем меньше попыток
            attempts = 2
        else:
            attempts = 3
            
        times = []
        for attempt in range(attempts):
            array = np.random.randint(-10**6, 10**6, size=size, dtype=np.int32)
            time_taken = measure_sorting_time(lib, array)
            times.append(time_taken)
        
        avg_time = np.mean(times)
        results.append({
            'implementation': implementation_name,
            'size': size,
            'time': avg_time
        })
        print(f"  Размер: {size}, Время: {avg_time:.4f} сек")
    
    return results

def experiment_duplicates(lib, implementation_name):
    """
    Эксперимент: зависимость времени от количества повторяющихся элементов
    """
    print(f"Эксперимент: повторяющиеся элементы ({implementation_name})")
    
    sizes = [BASE_SIZE // 10, BASE_SIZE, BASE_SIZE * 10]
    duplicate_ratios = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    results = []
    
    for size in sizes:
        for duplicate_ratio in duplicate_ratios:
            times = []
            for attempt in range(3):
                array = generate_array_with_duplicates(size, duplicate_ratio)
                time_taken = measure_sorting_time(lib, array)
                times.append(time_taken)
            
            avg_time = np.mean(times)
            results.append({
                'implementation': implementation_name,
                'size': size,
                'duplicate_ratio': duplicate_ratio,
                'time': avg_time
            })
            print(f"  Размер: {size}, Повторения: {duplicate_ratio:.2f}, Время: {avg_time:.4f} сек")
    
    return results

def plot_sortedness_results(all_results, output_dir):
    """График зависимости времени от степени отсортированности"""
    plt.figure(figsize=(12, 8))
    
    for implementation in IMPLEMENTATIONS.keys():
        impl_results = [r for r in all_results if r['implementation'] == implementation]
        
        # Группируем по размеру массива
        sizes = sorted(set(r['size'] for r in impl_results))
        
        for size in sizes:
            size_results = [r for r in impl_results if r['size'] == size]
            sortedness = [r['sortedness'] for r in size_results]
            times = [r['time'] for r in size_results]
            
            plt.plot(sortedness, times, 'o-', label=f'{implementation} (size={size})')
    
    plt.xlabel('Степень отсортированности')
    plt.ylabel('Время выполнения (сек)')
    plt.title('Зависимость времени выполнения от степени отсортированности массива')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / "sortedness_dependency.png", dpi=300, bbox_inches='tight')
    plt.close()

def plot_size_results(all_results, output_dir):
    """График зависимости времени от размера массива"""
    plt.figure(figsize=(12, 8))
    
    for implementation in IMPLEMENTATIONS.keys():
        impl_results = [r for r in all_results if r['implementation'] == implementation]
        sizes = [r['size'] for r in impl_results]
        times = [r['time'] for r in impl_results]
        
        plt.loglog(sizes, times, 'o-', label=implementation, linewidth=2, markersize=8)
    
    # Теоретическая сложность O(n log n) для ShellSort
    if all_results:
        # Используем первую реализацию для масштабирования
        first_impl = list(IMPLEMENTATIONS.keys())[0]
        first_results = [r for r in all_results if r['implementation'] == first_impl]
        if first_results:
            sizes = [r['size'] for r in first_results]
            times = [r['time'] for r in first_results]
            
            theoretical_x = np.array(sizes)
            # Масштабируем теоретическую кривую к первой точке
            scale_factor = times[0] / (sizes[0] * np.log2(sizes[0]))
            theoretical_y = theoretical_x * np.log2(theoretical_x) * scale_factor
            
            plt.loglog(theoretical_x, theoretical_y, 'k--', label='Теоретическая O(n log n)', alpha=0.7)
    
    plt.xlabel('Размер массива')
    plt.ylabel('Время выполнения (сек)')
    plt.title('Зависимость времени выполнения от размера массива')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / "size_dependency.png", dpi=300, bbox_inches='tight')
    plt.close()

def plot_duplicates_results(all_results, output_dir):
    """График зависимости времени от количества повторяющихся элементов"""
    plt.figure(figsize=(12, 8))
    
    for implementation in IMPLEMENTATIONS.keys():
        impl_results = [r for r in all_results if r['implementation'] == implementation]
        
        # Группируем по размеру массива
        sizes = sorted(set(r['size'] for r in impl_results))
        
        for size in sizes:
            size_results = [r for r in impl_results if r['size'] == size]
            duplicate_ratios = [r['duplicate_ratio'] for r in size_results]
            times = [r['time'] for r in size_results]
            
            plt.plot(duplicate_ratios, times, 'o-', label=f'{implementation} (size={size})')
    
    plt.xlabel('Доля повторяющихся элементов')
    plt.ylabel('Время выполнения (сек)')
    plt.title('Зависимость времени выполнения от количества повторяющихся элементов')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / "duplicates_dependency.png", dpi=300, bbox_inches='tight')
    plt.close()

def plot_comparison_summary(all_sortedness, all_size, all_duplicates, output_dir):
    """Сводные графики сравнения реализаций"""
    
    # Сводный график по размеру массива
    plt.figure(figsize=(12, 8))
    for implementation in IMPLEMENTATIONS.keys():
        size_results = [r for r in all_size if r['implementation'] == implementation]
        sizes = [r['size'] for r in size_results]
        times = [r['time'] for r in size_results]
        plt.loglog(sizes, times, 'o-', label=implementation, linewidth=2, markersize=8)
    
    # Теоретическая сложность O(n log n)
    if all_size:
        first_impl = list(IMPLEMENTATIONS.keys())[0]
        first_results = [r for r in all_size if r['implementation'] == first_impl]
        if first_results:
            sizes = [r['size'] for r in first_results]
            times = [r['time'] for r in first_results]
            
            theoretical_x = np.array(sizes)
            scale_factor = times[0] / (sizes[0] * np.log2(sizes[0]))
            theoretical_y = theoretical_x * np.log2(theoretical_x) * scale_factor
            
            plt.loglog(theoretical_x, theoretical_y, 'k--', label='Теоретическая O(n log n)', alpha=0.7)
    
    plt.xlabel('Размер массива')
    plt.ylabel('Время выполнения (сек)')
    plt.title('Сравнение реализаций: зависимость от размера массива')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / "implementation_comparison_size.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Сводный график по отсортированности (для BASE_SIZE)
    plt.figure(figsize=(12, 8))
    for implementation in IMPLEMENTATIONS.keys():
        sortedness_results = [r for r in all_sortedness if r['implementation'] == implementation and r['size'] == BASE_SIZE]
        sortedness = [r['sortedness'] for r in sortedness_results]
        times = [r['time'] for r in sortedness_results]
        plt.plot(sortedness, times, 'o-', label=implementation, linewidth=2, markersize=8)
    
    plt.xlabel('Степень отсортированности')
    plt.ylabel('Время выполнения (сек)')
    plt.title('Сравнение реализаций: зависимость от отсортированности')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / "implementation_comparison_sortedness.png", dpi=300, bbox_inches='tight')
    plt.close()

def save_results_to_csv(all_sortedness, all_size, all_duplicates, output_dir):
    """Сохранение всех результатов в CSV файлы"""
    
    # Результаты по отсортированности
    with open(output_dir / "sortedness_results.csv", 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['implementation', 'size', 'sortedness', 'time'])
        writer.writeheader()
        for result in all_sortedness:
            writer.writerow(result)
    
    # Результаты по размеру
    with open(output_dir / "size_results.csv", 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['implementation', 'size', 'time'])
        writer.writeheader()
        for result in all_size:
            writer.writerow(result)
    
    # Результаты по повторениям
    with open(output_dir / "duplicates_results.csv", 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['implementation', 'size', 'duplicate_ratio', 'time'])
        writer.writeheader()
        for result in all_duplicates:
            writer.writerow(result)

def main():
    """
    Основная функция тестирования
    """
    print("Начало тестирования зависимости времени выполнения от характеристик массивов")
    print(f"Тестируемые реализации: {list(IMPLEMENTATIONS.keys())}")
    print(f"Базовый размер массива: {BASE_SIZE}")
    print(f"Количество потоков: {THREADS_NUMS}")
    
    # Создаем директорию для результатов
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(f"./array_characteristics_experiments/{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Установка параметров OpenMP
    os.environ['OMP_NUM_THREADS'] = str(THREADS_NUMS)
    os.environ['OMP_SCHEDULE'] = 'dynamic,4096'
    
    all_sortedness_results = []
    all_size_results = []
    all_duplicates_results = []
    
    # Тестирование для каждой реализации
    for implementation, lib_path in IMPLEMENTATIONS.items():
        print(f"\n--- Тестирование реализации: {implementation} ---")
        
        try:
            lib = load_library(lib_path)
            
            # Эксперимент 1: степень отсортированности
            sortedness_results = experiment_sortedness(lib, implementation)
            all_sortedness_results.extend(sortedness_results)
            
            # Эксперимент 2: размер массива
            size_results = experiment_array_size(lib, implementation)
            all_size_results.extend(size_results)
            
            # Эксперимент 3: повторяющиеся элементы
            duplicates_results = experiment_duplicates(lib, implementation)
            all_duplicates_results.extend(duplicates_results)
            
        except Exception as e:
            print(f"Ошибка при тестировании {implementation}: {e}")
    
    # Сохранение результатов
    save_results_to_csv(all_sortedness_results, all_size_results, all_duplicates_results, output_dir)
    
    # Построение графиков
    print("\nПостроение графиков...")
    plot_sortedness_results(all_sortedness_results, output_dir)
    plot_size_results(all_size_results, output_dir)
    plot_duplicates_results(all_duplicates_results, output_dir)
    plot_comparison_summary(all_sortedness_results, all_size_results, all_duplicates_results, output_dir)
    
    print(f"\nВсе результаты сохранены в директории: {output_dir}")
    print("Тестирование завершено!")

if __name__ == "__main__":
    main()