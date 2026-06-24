

dir_resources = "/Users/edison/Desktop/GeneralProjects/MROX/MLUX/resources"
dir_models = "/Users/edison/Desktop/GeneralProjects/MROX/MLUX/models"

dir_dataset_raw = dir_resources + "/dataset_raw"
dir_matrix_position = dir_resources + "/picturesZones"

dir_dataset_3unit = dir_resources + "/dataset_3unit.npz" # Units 1's, Tens 10's, Hundreds 100's
dir_model_tf_lite = dir_models + "/model.tflite"

import sys

def getLabelByName(imagePath): # get the label string from a image in "number_label_matrixPosition.jpg" format. The images are taken with the script: 'takePicture2.ino'
    label = str(imagePath)
    label = label.split("/")[-1]
    label = label.split(".")[0]
    return label.split("_")[1], label.split("_")[0] 

def progress(count, total, status=''):
    bar_len = 60
    filled_len = int(round(bar_len * count / float(total)))

    percents = round(100.0 * count / float(total), 1)
    bar = '=' * filled_len + '-' * (bar_len - filled_len)

    sys.stdout.write('[%s] %s%s - %s\r' % (bar, percents, '%', status))
    sys.stdout.flush()