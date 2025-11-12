#include <thread>
#include <vector>
#include <iterator>
#include <functional>
#include <algorithm>

template<typename RandomIt, typename Compare = std::less<typename std::iterator_traits<RandomIt>::value_type>>
void shellSort(RandomIt first, RandomIt last, const size_t num_threads = std::thread::hardware_concurrency(), Compare comp = Compare{}) {
    using diff_type = typename std::iterator_traits<RandomIt>::difference_type;
    diff_type size = std::distance(first, last);

    diff_type gap = 1;
    while (gap < size / 3) {
        gap = gap * 3 + 1;
    }

    while (gap > 0) {
        std::vector<std::thread> threads;
        
        diff_type base_chunk_size = gap / num_threads;
        diff_type remainder = gap % num_threads;
        
        diff_type start_index = 0;
        
        for (unsigned int t = 0; t < num_threads; ++t) {
            diff_type chunk_size = base_chunk_size + (t < remainder ? 1 : 0);
            
            if (chunk_size > 0) {
                diff_type thread_start = start_index;
                diff_type thread_end = start_index + chunk_size;
                
                threads.emplace_back([first, last, thread_start, thread_end, gap, comp]() {
                    for (diff_type start = thread_start; start < thread_end; ++start) {
                        for (RandomIt i = first + start + gap; i < last; i += gap) {
                            auto temp = std::move(*i);
                            RandomIt j = i;
                            
                            while (j >= first + start + gap && comp(temp, *(j - gap))) {
                                *j = std::move(*(j - gap));
                                j -= gap;
                            }
                            *j = std::move(temp);
                        }
                    }
                });
                
                start_index += chunk_size;
            }
        }
        
        // Ждем завершения всех потоков
        for (auto& thread : threads) {
            thread.join();
        }
        
        gap /= 3;
    }
}

extern "C" 
{
    void shellSort(int *array, const size_t size, const size_t threads)
    {
        shellSort(array, array + size, threads);
    }
}