
#ifndef __MATRIX__
#define __MATRIX__

#include <stdio.h>

typedef unsigned char uint8;

template <class Rt>
class Matrix {
public:
	int heigth;
	int width;
	int length;
	Rt *data;
	
	Matrix(int h = 0, int w = 0) {
		this->heigth = h; this->width = w;
		this->length = h*w;
		this->data = new Rt[h*w];
	}
	
	Matrix(int h, int w, Rt *s) {
		this->heigth = h; this->width = w;
		this->length = h*w;
		this->data = NULL; // ?
		delete this->data;
		//this->data = new float[h, w];
		this->data = s;
	}
	
	~Matrix() {
		if(data != NULL) {
			this->data = NULL; // ?
			delete[] this->data;
		}
	}
	
// Basics
	
	void copydata(Rt *s) {
		for(int i = this->length; i-- ; ) *(this->data + i) = *(s + i);
	}
	
	void copy(Matrix<Rt> &s) {
		this->heigth = s.heigth; this->width = s.width;
		this->length = s.length;
		for(int i = this->length; i-- ; ) *(this->data + i) = *(s.data + i);
	}
	
	void releaseMem() {
		if(data != NULL) {
			delete [] data;
			this->data = NULL;
		}
	}
	
	Rt getValue(const int element) {
		return *(this->data + element);
	}
	
	Rt getValue(const int y_c, const int x_c) {
		return *(this->data + y_c * this->width + x_c);
	}
	
	Rt getHValue(const int x_c, const int y_c) {
		return *(this->data + y_c * this->heigth + x_c);
	}
	
	void setValue(Rt val, const int y_c, const int x_c) {
		*(this->data + y_c * this->width + x_c) = val;
	}
	
	void setValue(Rt val, const int element) {
		*(this->data + element) = val;
	}
	
	void setHValue(Rt val, const int x_c, const int y_c) {
		*(this->data + y_c * this->heigth + x_c) = val;
	}

// Custom
	
	void setPlus(const int y_c, const int x_c) {
		*(this->data + y_c * this->width + x_c) += 1;
	}
	
	void zeros() {
		for(int i = this->length; i-- ; ) *(this->data + i) = 0.0;
	}
	
	void subMatrix(Matrix<Rt> &s, int initY, int initX, int hei, int wid) { // 0,37 -> 0..36
		s = Matrix(hei,wid);
		--initY;
		--initX;
		if(initY < 0 || initX < 0)
			return;
		
		int index = 0;
		for(int js = 0; js < wid; js++){
			for(int is = 0; is < hei; is++) {
				s.setValue(getValue(initY + is, initX + js), index++);
			}
		}
	}
	
	double totalsum(void) {
		double sum = 0.0;
		for(int i = this->length; i-- ; ) sum += *(this->data + i);
		return sum;
	}
	
	int getValueInZeros(int y_c, int x_c) { // add a initial and final column and row with zeros
		if((x_c == 0) || (x_c >= this->width + 1) || (y_c == 0) || (y_c >= this->heigth + 1)) {
			return 0;
		} else return getHValue(--y_c, --x_c);
	}
	
	Rt max() {
		Rt maxs =  *(this->data);
		for(int i = this->length; i--; ) {
			if(*(this->data + i) > maxs) maxs = *(this->data + i);
		}
		return maxs;
	}
	
};

#endif
