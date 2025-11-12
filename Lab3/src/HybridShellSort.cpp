#include "ShellSort.hpp"

#include <iterator>
#include <functional>
#include <omp.h>

template<typename RandomIt, typename Compare = std::less<typename std::iterator_traits<RandomIt>::value_type>>
void shellSort(RandomIt first, RandomIt last, const size_t threads=omp_get_max_threads(), Compare comp = Compare{}) {
    using diff_type = typename std::iterator_traits<RandomIt>::difference_type;
    diff_type size = std::distance(first, last);
    

    diff_type gap = 1;
    while (gap < size / 3) {
        gap = gap * 3 + 1;
    }

    while (gap > 0) {
        if (gap >= threads * 2) {
            // Балансировка нагрузки - распределяем подмассивы по потокам
            diff_type chunks_per_thread = (gap + threads - 1) / threads;
            
            #pragma omp parallel for num_threads(threads)
            for (int t = 0; t < threads; ++t) {
                diff_type start = t * chunks_per_thread;
                diff_type end = std::min(start + chunks_per_thread, gap);
                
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
            }
        } else {
            for (RandomIt i = first + gap; i != last; ++i) {
                auto temp = std::move(*i);
                RandomIt j = i;
                
                while (j >= first + gap && comp(temp, *(j - gap))) {
                    *j = std::move(*(j - gap));
                    j -= gap;
                }
                *j = std::move(temp);
            }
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