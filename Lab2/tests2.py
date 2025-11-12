import numpy as np
import matplotlib.pyplot as plt
import ctypes
import time
import os
from pathlib import Path
from datetime import datetime

IMPLEMENTATIONS = {
    'findElem': './build/libfindElem.so',
    'findElemMin': './build/libfindElemMin.so', 
    'findElemBreak': './build/libfindElemBreak.so'
}

SCHEDULES = ['static', 'dynamic, 4096', 'guided, 4096']

def mean_absolute_deviation(data):
    """Вычисляет среднее абсолютное отклонение"""
    return np.mean(np.abs(data - np.mean(data)))

def load_library(lib_path):
    """Загрузка библиотеки и настройка типов"""
    lib = ctypes.CDLL(lib_path)
    lib.findElem.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int
    ]
    lib.findElem.restype = ctypes.c_int
    return lib

def measure_performance_vs_range_with_speedup(implementation: str, schedule: str):
    """
    Измеряет производительность и ускорение для разных диапазонов случайных чисел
    Возвращает результаты для 1 и 16 потоков
    """
    # Установка schedule
    os.environ['OMP_SCHEDULE'] = schedule
    
    lib_path = IMPLEMENTATIONS[implementation]
    lib = load_library(lib_path)
    
    size = 10**7
    attempts = 5
    
    # 10 точек с логарифмическим распределением
    ranges = [10**i for i in range(0, 10)]  # от 10^0 до 10^9
    
    results_1_thread = []
    results_16_threads = []
    
    for range_val in ranges:
        print(f"Тестирование {implementation} с диапазоном ±{range_val:,}")
        
        # Измерение для 1 потока
        times_1 = []
        for attempt in range(attempts):
            array = np.random.randint(-range_val, range_val, size=size, dtype=np.int32)
            array_ptr = array.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
            target = np.random.randint(-range_val, range_val)
            
            start_time = time.time()
            result = lib.findElem(array_ptr, size, target, 1)
            end_time = time.time()
            times_1.append(end_time - start_time)
        
        avg_time_1 = np.mean(times_1)
        mad_time_1 = mean_absolute_deviation(times_1)
        results_1_thread.append((range_val, avg_time_1, mad_time_1))
        
        # Измерение для 16 потоков
        times_16 = []
        for attempt in range(attempts):
            array = np.random.randint(-range_val, range_val, size=size, dtype=np.int32)
            array_ptr = array.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
            target = np.random.randint(-range_val, range_val)
            
            start_time = time.time()
            result = lib.findElem(array_ptr, size, target, 16)
            end_time = time.time()
            times_16.append(end_time - start_time)
        
        avg_time_16 = np.mean(times_16)
        mad_time_16 = mean_absolute_deviation(times_16)
        results_16_threads.append((range_val, avg_time_16, mad_time_16))
    
    return results_1_thread, results_16_threads

def measure_performance_vs_range(implementation: str, schedule: str, threads: int = 16):
    """
    Измеряет производительность для разных диапазонов случайных чисел
    """
    # Установка schedule
    os.environ['OMP_SCHEDULE'] = schedule
    
    lib_path = IMPLEMENTATIONS[implementation]
    lib = load_library(lib_path)
    
    size = 10**7
    attempts = 5
    
    # 10 точек с логарифмическим распределением
    ranges = [10**i for i in range(0, 10)]  # от 10^0 до 10^9
    
    results = []
    
    for range_val in ranges:
        print(f"Тестирование {implementation} с диапазоном ±{range_val:,}")
        
        attempt_times = []
        for attempt in range(attempts):
            # Генерация массива с текущим диапазоном
            array = np.random.randint(-range_val, range_val, size=size, dtype=np.int32)
            array_ptr = array.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
            
            # Целевой элемент также в пределах текущего диапазона
            target = np.random.randint(-range_val, range_val)
            
            start_time = time.time()
            result = lib.findElem(array_ptr, size, target, threads)
            end_time = time.time()
            
            attempt_times.append(end_time - start_time)
        
        avg_time = np.mean(attempt_times)
        mad_time = mean_absolute_deviation(attempt_times)
        results.append((range_val, avg_time, mad_time))
    
    return results

def plot_range_vs_time_static_only():
    """
    Строит график зависимости времени выполнения от диапазона случайных чисел
    только для static schedule
    """
    threads = 16
    
    plt.figure(figsize=(12, 8))
    
    colors = ['blue', 'red', 'green']
    markers = ['o', 's', '^']
    
    for i, implementation in enumerate(IMPLEMENTATIONS.keys()):
        print(f"Измерение для {implementation} с schedule=static")
        
        results = measure_performance_vs_range(implementation, "static", threads)
        ranges = [r[0] for r in results]
        times = [r[1] for r in results]
        errors = [r[2] for r in results]
        
        plt.errorbar(ranges, times, yerr=errors, 
                   marker=markers[i], color=colors[i], linestyle='-',
                   label=f'{implementation}', 
                   capsize=4, capthick=1, alpha=0.8, linewidth=2)
    
    plt.yscale('log')
    plt.xscale('log')
    plt.xlabel('Диапазон случайных чисел (логарифмическая шкала)')
    plt.ylabel('Время выполнения (сек)')
    plt.title('Зависимость времени выполнения от диапазона случайных чисел\n(16 потоков, static schedule)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Сохранение графика
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = Path(f"./images/{timestamp}")
    directory.mkdir(parents=True, exist_ok=True)
    
    plt.savefig(directory / "range_vs_time_static.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"График сохранен в: {directory / 'range_vs_time_static.png'}")
    
def plot_range_vs_speedup_static_only():
    """
    Строит график зависимости ускорения от диапазона случайных чисел
    только для static schedule
    """
    plt.figure(figsize=(12, 8))
    
    colors = ['blue', 'red', 'green']
    markers = ['o', 's', '^']
    
    for i, implementation in enumerate(IMPLEMENTATIONS.keys()):
        print(f"Измерение ускорения для {implementation} с schedule=static")
        
        results_1, results_16 = measure_performance_vs_range_with_speedup(implementation, "static")
        
        ranges = [r[0] for r in results_1]
        
        # Расчет ускорения
        speedups = []
        speedup_errors = []
        
        for j in range(len(ranges)):
            time_1 = results_1[j][1]
            time_16 = results_16[j][1]
            speedup = time_1 / time_16
            
            # Погрешность ускорения через propagation of uncertainty
            error_1 = results_1[j][2]
            error_16 = results_16[j][2]
            speedup_error = speedup * np.sqrt((error_1/time_1)**2 + (error_16/time_16)**2)
            
            speedups.append(speedup)
            speedup_errors.append(speedup_error)
        
        plt.errorbar(ranges, speedups, yerr=speedup_errors, 
                   marker=markers[i], color=colors[i], linestyle='-',
                   label=f'{implementation}', 
                   capsize=4, capthick=1, alpha=0.8, linewidth=2)
    
    plt.xscale('log')
    plt.xlabel('Диапазон случайных чисел (логарифмическая шкала)')
    plt.ylabel('Ускорение')
    plt.title('Зависимость ускорения от диапазона случайных чисел\n(16 потоков vs 1 поток, static schedule)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Добавляем линию идеального ускорения
    plt.axhline(y=16, color='black', linestyle='--', alpha=0.5, label='Идеальное ускорение (16×)')
    plt.legend()
    
    # Сохранение графика
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = Path(f"./images/{timestamp}")
    directory.mkdir(parents=True, exist_ok=True)
    
    plt.savefig(directory / "range_vs_speedup_static.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"График ускорения сохранен в: {directory / 'range_vs_speedup_static.png'}")

# Добавляем вызов этой функции в main()
def main():
    """
    Основная функция тестирования
    """
    print("Начало тестирования...")
    
    # Существующие тесты
    all_results = {}
    all_raw_data = []
    
    for implementation in IMPLEMENTATIONS.keys():
        for schedule in SCHEDULES:
            print(f"Тестирование: {implementation} с schedule={schedule}")
            try:
                results = measure_performance_for_schedule(implementation, schedule)
                all_results[(implementation, schedule)] = results
                _, _, _, _, _, _, raw_data = results
                all_raw_data.extend(raw_data)
            except Exception as e:
                print(f"Ошибка: {e}")
    
    # НОВЫЙ ГРАФИК: зависимость от диапазона (только static)
    print("\n" + "="*50)
    print("Построение графика зависимости от диапазона случайных чисел")
    print("(только static schedule)")
    print("="*50)
    plot_range_vs_time_static_only()
    plot_range_vs_speedup_static_only()
    
    print("\nТестирование завершено!")
    
if __name__ == "__main__":
    main()