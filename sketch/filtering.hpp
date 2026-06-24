
#ifndef __FILTER__
#define __FILTER__

#include <stdio.h>
#include "matrix.h"

//#include <iostream>
//#include <string>

#include "constants.h"

//using namespace std;

//inline void printArray(int *s, int len, bool withLine) {
//    if(withLine)
//        for(int i = 0; i < len; i++) cout << i << "\t" << to_string(s[i]) << endl;
//    else
//        for(int i = 0; i < len; i++) cout << to_string(s[i]) << endl;
//}
//
//inline void printArray(uint8 *s, int len) {
//    for(int i = 0; i < len; i++) cout << i << "\t" << to_string(s[i]) << endl;
//}
//
//inline void printMatrix(Matrix<uint8> &input, bool withLine) {
//    if(withLine) for(int i  = 0; i < input.length; i++) cout << i << "\t" << to_string(input.getValue(i)) << endl;
//    else for(int i  = 0; i < input.length; i++) cout << to_string(input.getValue(i)) << endl;
//    cout << endl;
//}

// Independent

inline int sum(uint8 *s, int len) {
    int summ = 0;
    for(int i = len; i--; ) summ += *(s + i);
    return summ;
}

inline void array2zeros(int *arr, int len) { // Also a copy in "neural.hpp"
    for(int i = len; i--; ) *(arr + i) = 0;
}

inline int rounds(double in) {
    if(in - (int)in < 0.5)
        return (int) in;
    else
        return (int) in + 1;
}

inline float maxOfThree(float a, float b, float c) {
    float firstRound = a > b ? a : b;
    return firstRound > c ? firstRound : c;
}

void allFilters(Matrix<uint8> &dImage);

void convolution(Matrix<int> &x, int *h);

void convolution(Matrix<int> &input, int *h, Matrix<int> &output);

#endif
