
#include "filtering.hpp"
#include "cellcleaner.hpp"

#include "math.h"
#define PI 3.14159265

void allFilters(Matrix<uint8> &dImage) {
    
    // Canny edge //
    
    int B[9] = {2,4,5,4,9,12,5,12,15};
    
    const int size_h = dImage.heigth;
    const int size_w = dImage.width;
    
    Matrix<int> A(size_h, size_w);
    for(int i = dImage.length; i--; ) A.setValue((int)dImage.getValue(i), i);
    convolution(A, B);
    
    int KGx[9] = {-1,0,1,-2,0,2,-1,0,1};
    Matrix<int> Filtered_X(size_h, size_w);
    convolution(A, KGx, Filtered_X);
    
    int KGy[9] = {1,2,1,0,0,0,-1,-2,-1};
    Matrix<int> Filtered_Y(size_h, size_w);
    convolution(A, KGy, Filtered_Y);
    
    A.releaseMem();
    
    Matrix<uint8> arah(size_h, size_w);
    for(int i = size_h; i--; ) {
        for(int j = size_w; j--; ) {
            float comp = atan2((float)Filtered_Y.getValue(i,j), (float)Filtered_X.getValue(i,j));
            if(comp < 0.0) comp += 2.0 * PI;

            if((comp >= 0.3926991 && comp < 1.178097) || (comp >= 3.5342917 && comp < 4.3196899))
                arah.setValue(45, i, j);
            else if((comp >= 1.178097 && comp < 1.9634954) || (comp >= 4.3196899 && comp < 5.1050881))
                arah.setValue(90, i, j);
            else if((comp >= 1.9634954 && comp < 2.7488936) || (comp >= 5.1050881 && comp < 5.8904862))
                arah.setValue(135, i, j);
            else
                arah.setValue(0, i,j);
        }
    }
    
    Matrix<float> magnitude(size_h, size_w);
    for(int i = magnitude.length; i--; ) {
        const float xe = Filtered_X.getValue(i);
        const float ye = Filtered_Y.getValue(i);
        magnitude.setValue(sqrt(xe * xe + ye * ye), i);
    }
    
    Filtered_X.releaseMem();
    Filtered_Y.releaseMem();
    
    Matrix<float> BW(size_h, size_w);
    BW.zeros();
    
    for(int i = 1; i < size_h-1; i++) {
        for(int j = 1; j < size_w-1; j++) {
            bool val;
            const uint8 comp = arah.getHValue(i,j);
            const float comp2 = magnitude.getHValue(i,j);
            
            if(comp == 0)
                val = comp2 == maxOfThree(magnitude.getHValue(i,j-1), comp2, magnitude.getHValue(i,j+1));
            else if(comp == 45)
                val = comp2 == maxOfThree(magnitude.getHValue(i+1,j-1), comp2, magnitude.getHValue(i-1,j+1));
            else if(comp == 90)
                val = comp2 == maxOfThree(magnitude.getHValue(i+1,j), comp2, magnitude.getHValue(i-1,j));
            else
                val = comp2 == maxOfThree(magnitude.getHValue(i+1,j+1), comp2, magnitude.getHValue(i-1,j-1));
            
            if(val) BW.setHValue(comp2, i , j);
        }
    }
    
    arah.releaseMem();
    magnitude.releaseMem();
    
    const float maximum = BW.max();
    const float T_Low = Canny_Low * maximum;
    const float T_High = Canny_High * maximum;
    
    dImage.zeros();
    
    for(int i = dImage.heigth; i--; ) {
        for(int j = dImage.width; j--; ) {
            if(BW.getHValue(i, j) < T_Low) dImage.setHValue(0, i, j);
            else if(BW.getHValue(i, j) > T_High) dImage.setHValue(255, i, j);
            else if(BW.getHValue(i+1, j) > T_High || BW.getHValue(i-1, j) > T_High ||
                    BW.getHValue(i, j+1) > T_High || BW.getHValue(i, j-1) > T_High ||
                    BW.getHValue(i-1, j-1) > T_High || BW.getHValue(i-1, j+1) > T_High ||
                    BW.getHValue(i+1, j+1) > T_High || BW.getHValue(i+1, j-1) > T_High) dImage.setHValue(255, i, j);
        }
    }
    
    BW.releaseMem();
    
    // Cell filter //
    
    for(int i = 0; i < digit_image_h; i++) {
        dImage.setValue(0, 0, i);
        dImage.setValue(0, 925 + i); // 925 = (digit_image_w - 1) * digit_image_h
    }

    for(int i = 0; i < digit_image_w; i++) {
        dImage.setValue(0, i * digit_image_h);
        dImage.setValue(0, (i * digit_image_h) - 1);
    }

    HighClean(dImage);

    for(int i = 0; i < dImage.length; i++)
        if(dImage.getValue(i) != 0)
            dImage.setValue(255, i);
}

static int zH[imSize];

void convolution(Matrix<int> &x, int *h) {
    
    for(int i = x.heigth; i--; ) {
        for(int j = x.width; j--; ) {
            zH[i * digit_image_w + j] =
                x.getValueInZeros(i, j)     * h[8] +
                x.getValueInZeros(i, j+1)   * h[7] +
                x.getValueInZeros(i, j+2)   * h[6] +
                x.getValueInZeros(i+1, j)   * h[5] +
                x.getValueInZeros(i+1, j+1) * h[4] +
                x.getValueInZeros(i+1, j+2) * h[3] +
                x.getValueInZeros(i+2, j)   * h[2] +
                x.getValueInZeros(i+2, j+1) * h[1] +
                x.getValueInZeros(i+2, j+2) * h[0];
        }
    }

    for(int i = x.heigth; i--; )
        for(int j = x.width; j--; )
            x.setHValue(zH[i * digit_image_w + j], i, j);
}

void convolution(Matrix<int> &input, int *h, Matrix<int> &output) {
    int val;
    for(int i = input.heigth; i--; ) {
        for(int j = input.width; j--; ) {
            val =
                input.getValueInZeros(i, j)     * h[8] +
                input.getValueInZeros(i, j+1)   * h[7] +
                input.getValueInZeros(i, j+2)   * h[6] +
                input.getValueInZeros(i+1, j)   * h[5] +
                input.getValueInZeros(i+1, j+1) * h[4] +
                input.getValueInZeros(i+1, j+2) * h[3] +
                input.getValueInZeros(i+2, j)   * h[2] +
                input.getValueInZeros(i+2, j+1) * h[1] +
                input.getValueInZeros(i+2, j+2) * h[0];
            output.setHValue(val, i, j);
        }
    }
}
