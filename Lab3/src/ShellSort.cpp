#include "ShellSort.hpp"

#include <iterator>
#include <functional>

template<typename RandomIt, typename Compare = std::less<typename std::iterator_traits<RandomIt>::value_type>>
void shellSort(RandomIt first, RandomIt last, Compare comp = Compare{}) {
    using diff_type = typename std::iterator_traits<RandomIt>::difference_type;
    diff_type size = std::distance(first, last);
    
    // Вычисляем начальный шаг по последовательности Марцина Циура
    diff_type gap = 1;
    while (gap < size / 3) {
        gap = gap * 3 + 1;
    }

    // Последовательное уменьшение шага
    while (gap > 0) {
        for (RandomIt i = first + gap; i != last; ++i) {
            auto temp = std::move(*i);
            RandomIt j = i;
            
            while (j >= first + gap && comp(temp, *(j - gap))) {
                *j = std::move(*(j - gap));
                j -= gap;
            }
            *j = std::move(temp);
        }
        gap /= 3;
    }
}

extern "C" 
{
    void shellSort(int *array, const size_t size, const size_t threads)
    {
        shellSort(array, array + size);
    }
}