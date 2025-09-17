#include "maxArray.h"

int maxArray(const int *array, const size_t size, const int threads)
{
    int  max   = -1;                ///< The maximal element
    #pragma omp parallel num_threads(threads) shared(array, size) reduction(max: max) default(none)
    {
        #pragma omp for
        for(size_t i = 0; i < size; i++)
        {
            if(array[i] > max)
            {
                max = array[i];
            }
        }
    }
    return max;
}