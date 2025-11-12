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
        
        diff_type chunk_size = (gap + num_threads - 1) / num_threads;
        
        for (unsigned int t = 0; t < num_threads; ++t) {
            threads.emplace_back([first, last, t, chunk_size, gap, comp]() {
                diff_type start = t * chunk_size;
                diff_type end = std::min(start + chunk_size, gap);
                
                for (diff_type s = start; s < end; ++s) {
                    for (RandomIt i = first + s + gap; i < last; i += gap) {
                        auto temp = std::move(*i);
                        RandomIt j = i;
                        
                        while (j >= first + s + gap && comp(temp, *(j - gap))) {
                            *j = std::move(*(j - gap));
                            j -= gap;
                        }
                        *j = std::move(temp);
                    }
                }
            });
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