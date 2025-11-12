#include "findElem.h"

#include <stdbool.h>

int findElem(const int *array, const size_t size, const int target, const int threads)
{
    int index = -1;
    #pragma omp parallel for num_threads(threads) shared(array, size, index, target) schedule(runtime) default(none)
    for(int i=0; i < size; i++)
    {
        if(array[i] == target)
        {
            index = i;
            #pragma omp cancel for
        }
    }
    return index;
}