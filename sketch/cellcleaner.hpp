

#ifndef cellcleaner_hpp
#define cellcleaner_hpp

#include <stdio.h>
#include "matrix.h"
#include "constants.h"

//#include <iostream>
//#include <string>

void ClearStoreUnit();

void ToBuffer(int i, int j, int &totals);

void FromBuffer(int &i, int &j, int &empty);

void HighClean(Matrix<uint8> &numberZone);

inline double absol(double a) {
    if(a < 0) return -1.0 * a;
    else return a;
}


#endif /* cellcleaner_hpp */
