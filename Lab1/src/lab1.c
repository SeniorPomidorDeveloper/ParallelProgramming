#include <stdio.h>
#include <stdlib.h>

#include "maxArray.h"

int main(int argc, char** argv)
{
    const int count = 10000000;     ///< Number of array elements
    const int threads = atoi(argv[1]);         ///< Number of parallel threads to use
    const int random_seed = atoi(argv[2]); ///< RNG seed

    int* array = NULL;                 ///< The array we need to find the max in

    /* Initialize the RNG */
    srand(random_seed);

    /* Generate the random array */
    array = (int*)malloc(count*sizeof(int));
    for(int i=0; i<count; i++) { array[i] = rand(); }

    printf("======\nMax is: %d;\n", maxArray(array, count, threads));
    return(0);
}