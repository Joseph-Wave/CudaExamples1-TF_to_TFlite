
#include "neural.hpp"

int classifier(uint8 *image) {
    
    array2zeros(net_hidden,no_of_hidden_units);
    array2zeros(net_y, no_of_hidden_units);
    array2zeros(net_output, no_of_output_units);
    array2zeros(net_z, no_of_output_units);
    
    for(int i = no_of_input_units; i--; )
        *(input + i) = (double)(*(image + i)) / 255.0;
    
    double summ;
    for(int j = 0; j < no_of_hidden_units; j++) {
        summ = 0.0;
        for(int i = 0; i < no_of_input_units; i++) {
            summ += *(input_to_hidden_weights + i * no_of_hidden_units + j) * input[i]; // From getHValue function
        }
        net_hidden[j] = summ;
    }
    
    for(int j = 0; j < no_of_hidden_units; j++)
        *(net_y + j) = sigmoid(*(net_hidden+j), 0);
    
    for(int k = 0; k < no_of_output_units; k++) {
        summ = 0.0;
        for(int j = 0; j < no_of_hidden_units; j++) {
            summ += *(hidden_to_output_weights + j * no_of_output_units + k) * (*(net_y + j)); // From getHValue function
        }
        net_output[k] = summ;
    }
    
    for(int k = 0; k < no_of_output_units; k++)
        *(net_z + k) = sigmoid(*(net_output+k), 0);
    
    double max = 0.0; int index = -1;
    for(int p = 0; p < no_of_output_units; p++) {
        if(*(net_z + p) > max) {
            max = *(net_z + p);
            index = p;
        }
    }
    
    return index;
}
