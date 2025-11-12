#include "findElem.h"
#include <omp.h>
#include <limits.h>
#include <stdbool.h>

int findElem(const int *array, const size_t size, const int target, const int threads)
{
    int index = INT_MAX;
    bool find = false;
    #pragma omp parallel for num_threads(threads) shared(array, target, size) firstprivate(find) reduction(min: index) schedule(runtime) default(none)
    for(size_t i = 0; i < size; ++i)
    {
        if (find) continue;

        if(array[i] == target)
        {
            index = i;
            find = true;
        }
    }
    if (index == INT_MAX) index = -1;
    return index;
}