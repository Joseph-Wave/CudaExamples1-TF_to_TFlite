
#include "cellcleaner.hpp"

static int StoreUnitIndex;
static int StoreUnit[imSize][2]; // index, i-j

void HighClean(Matrix<uint8> &numberZone) {
    
    for(int i = 1; i < numberZone.heigth-1; i++) {
        for(int j = 1; j < numberZone.width-1; j++) {

            ClearStoreUnit();
            int TotalAccess = 0;

            if(numberZone.getHValue(i,j) == 255) {
                ToBuffer(i, j, TotalAccess); numberZone.setHValue(100, i, j);
                int minX = j, minY = i;
                int maxX = j, maxY = i;
                
                if(numberZone.getHValue(i, j-1) == 255) { ToBuffer(i, j-1, TotalAccess); numberZone.setHValue(100, i, j-1); }
                if(numberZone.getHValue(i-1, j) == 255) { ToBuffer(i-1, j, TotalAccess); numberZone.setHValue(100, i-1, j); }
                if(numberZone.getHValue(i+1, j) == 255) { ToBuffer(i+1, j, TotalAccess); numberZone.setHValue(100, i+1, j); }
                if(numberZone.getHValue(i, j+1) == 255) { ToBuffer(i, j+1, TotalAccess); numberZone.setHValue(100, i, j+1); }
                
                if(numberZone.getHValue(i-1, j-1) == 255) { ToBuffer(i-1, j-1, TotalAccess); numberZone.setHValue(100, i-1, j-1); }
                if(numberZone.getHValue(i+1, j-1) == 255) { ToBuffer(i+1, j-1, TotalAccess); numberZone.setHValue(100, i+1, j-1); }
                if(numberZone.getHValue(i-1, j+1) == 255) { ToBuffer(i-1, j+1, TotalAccess); numberZone.setHValue(100, i-1, j+1); }
                if(numberZone.getHValue(i+1, j+1) == 255) { ToBuffer(i+1, j+1, TotalAccess); numberZone.setHValue(100, i+1, j+1); }
                
                int ki = 0, kj = 0, isEmpty = 0;
                FromBuffer(ki, kj, isEmpty);
                
                while(isEmpty >= 0) {
                    if(kj - 1 < minX) minX = kj;
                    if(ki - 1 < minY) minY = ki;
                    if(kj + 1 > maxX) maxX = kj;
                    if(ki + 1 > maxY) maxY = ki;
                    
                    if(numberZone.getHValue(ki, kj-1) == 255) { ToBuffer(ki, kj-1, TotalAccess); numberZone.setHValue(100, ki, kj-1); }
                    if(numberZone.getHValue(ki-1, kj) == 255) { ToBuffer(ki-1, kj, TotalAccess); numberZone.setHValue(100, ki-1, kj); }
                    if(numberZone.getHValue(ki+1, kj) == 255) { ToBuffer(ki+1, kj, TotalAccess); numberZone.setHValue(100, ki+1, kj); }
                    if(numberZone.getHValue(ki, kj+1) == 255) { ToBuffer(ki, kj+1, TotalAccess); numberZone.setHValue(100, ki, kj+1); }
                    
                    if(numberZone.getHValue(ki-1, kj-1) == 255) { ToBuffer(ki-1, kj-1, TotalAccess); numberZone.setHValue(100, ki-1, kj-1); }
                    if(numberZone.getHValue(ki-1, kj+1) == 255) { ToBuffer(ki-1, kj+1, TotalAccess); numberZone.setHValue(100, ki-1, kj+1); }
                    if(numberZone.getHValue(ki+1, kj-1) == 255) { ToBuffer(ki+1, kj-1, TotalAccess); numberZone.setHValue(100, ki+1, kj-1); }
                    if(numberZone.getHValue(ki+1, kj+1) == 255) { ToBuffer(ki+1, kj+1, TotalAccess); numberZone.setHValue(100, ki+1, kj+1); }
                    
                    FromBuffer(ki, kj, isEmpty);
                }
                
                //std::cout << TotalAccess << "\t" << absol(maxX-minX) << "\t" << absol(maxY - minY) << "\t" << minY << "\t" << minX << std::endl;
                
                if(TotalAccess < 36) {
                    for(int i3 = minY-1; i3 < maxY+1; i3++) {
                        for(int j3 = minX-1; j3 < maxX+1; j3++) {
                            if(numberZone.getHValue(i3,j3) == 100)
                                numberZone.setHValue(0, i3, j3);
                        }
                    }
                } else {
                    for(int i3 = minY-1; i3 < maxY+1; i3++) {
                        for(int j3 = minX-1; j3 < maxX+1; j3++) {
                            if(numberZone.getHValue(i3,j3) == 100)
                                numberZone.setHValue(200, i3, j3);
                        }
                    }
                }
            }
        }
    }
}

void ClearStoreUnit() {
    StoreUnitIndex = 0;
    for(int i = imSize; i--; ) {
        StoreUnit[i][0] = 0; StoreUnit[i][1] = 0;
    }
}

void ToBuffer(int i, int j, int &totals) {
    
    //std::cout << 1 << "\t" << StoreUnitIndex << "\t" << i << "\t" << j << std:: endl;
    
    bool siEsta = false;
    for(int k = 0; k <= StoreUnitIndex; k++) {
        siEsta = StoreUnit[k][0] == i && StoreUnit[k][1] == j;
    }
    
    if(!siEsta) { // es decir: no esta
        StoreUnit[StoreUnitIndex][0] = i;
        StoreUnit[StoreUnitIndex][1] = j;
        StoreUnitIndex++;
        totals++;
    }
}

void FromBuffer(int &i, int &j, int &empty) {
    
    StoreUnitIndex--;
    empty = StoreUnitIndex;
    
    if(StoreUnitIndex < 0) {
        empty = StoreUnitIndex;
        i = 0;
        j = 0;
    } else {
        i = (uint8)StoreUnit[StoreUnitIndex][0];
        j = (uint8)StoreUnit[StoreUnitIndex][1];
        
        StoreUnit[StoreUnitIndex][0] = 0;
        StoreUnit[StoreUnitIndex][1] = 0;
    }
    //std::cout << 2 << "\t" << StoreUnitIndex << "\t" << i << "\t" << j << std:: endl;
}
