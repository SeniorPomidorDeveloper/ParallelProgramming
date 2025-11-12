#include "ShellSort.hpp"

#include <omp.h>
#include <iterator>
#include <functional>
#include <iostream>

template<typename RandomIt, typename Compare = std::less<typename std::iterator_traits<RandomIt>::value_type>>
void shellSort(RandomIt first, RandomIt last, const size_t threads=omp_get_max_threads(), Compare comp = Compare{}) {
    using diff_type = typename std::iterator_traits<RandomIt>::difference_type;
    diff_type size = std::distance(first, last);

    diff_type gap = 1;
    while (gap < size / 3) {
        gap = gap * 3 + 1;
    }
    while (gap > 0) {
        #pragma omp parallel for num_threads(threads)
        for (diff_type start = 0; start < gap; ++start) {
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