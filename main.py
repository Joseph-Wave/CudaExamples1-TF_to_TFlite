
import PIL
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

import tensorflow as tf
from tensorflow import keras

import constants as const
import preprocessing as ssr

# STEP 0 : GROUP SAMPLES FOR EACH CAMERA POSITION
'''
dmp = const.dir_matrix_position
matrixPositions = [
    dmp + "/5001_0_0.jpg", dmp + "/4900_9_4.jpg",  dmp + "/14900_9_2.jpg", 
    dmp + "/4900_9_4.jpg",  dmp + "/4900_9_4.jpg", dmp + "/4900_9_4.jpg",
    dmp + "/19900_9_6.jpg", dmp + "/4900_9_4.jpg", dmp + "/24900_9_8.jpg"]
'''

# STEP 0.1 : DEFINE DIGIT ZONES IN A SAMPLE IMAGE, DO IT MANUALLY ONE BY ONE
'''
img = PIL.Image.open(matrixPositions[0]).convert('L')
img = np.asarray(img)
plt.imshow(img)
plt.show()
'''

# STEP 0.2 : CHECK YOUR MINIMUM ZONE, LIKE BEFORE DO IT UNITS, TENS AND THEN HUNDERDS
'''
cutsX = [107,153]; cutsY = [17,100] # 1's
#cutsX = [57,103]; cutsY = [17,100] # 10's
#cutsX = [7,53]; cutsY = [17,100] # 100's

fig = plt.figure(figsize=(3,3))
for i, name in enumerate(matrixPositions) :
    img = PIL.Image.open(name).convert('L')
    img = np.asarray(img)
    img = img[cutsY[0]:cutsY[1],cutsX[0]:cutsX[1]]
    ax = fig.add_subplot(331 + i)
    ax.imshow(img)
plt.show()
'''

# STEP 1 : CONSTRUCT DATASET IN SYNC WITH THE WAVE FILTER
'''
import zipfile
with zipfile.ZipFile(const.dir_dataset_raw + ".zip", 'r') as zip_ref:
    zip_ref.extractall(const.dir_resources)

import pathlib
dir_data = pathlib.Path(const.dir_dataset_raw)

cutsX = [107,153]; cutsY = [17,100] # 1's
i_ds, i_dw, i_ls = ssr.formatStuff(dir_data, cutsY, cutsX)
img_ds, img_dw, img_ls = np.copy(i_ds), np.copy(i_dw), np.copy(i_ls)

cutsX = [57,103]; cutsY = [17,100] # 10's
i_ds, i_dw, i_ls = ssr.formatStuff(dir_data, cutsY, cutsX)
img_ds = np.concatenate((img_ds, i_ds), axis=0)
img_dw = np.concatenate((img_dw, i_dw), axis=0)
img_ls = np.concatenate((img_ls, i_ls), axis=0)

cutsX = [7,53]; cutsY = [17,100] # 100's
i_ds, i_dw, i_ls = ssr.formatStuff(dir_data, cutsY, cutsX)
img_ds = np.concatenate((img_ds, i_ds), axis=0)
img_dw = np.concatenate((img_dw, i_dw), axis=0)
img_ls = np.concatenate((img_ls, i_ls), axis=0)

np.savez(const.dir_dataset_3unit, img_ds=img_ds, img_dw=img_dw, img_ls=img_ls)

import shutil
shutil.rmtree(const.dir_dataset_raw, ignore_errors=True)
'''

# STEP 2 : LOAD DATASET
'''
with np.load(const.dir_dataset_3unit) as data :
    train_ls = data['img_ls']
    train_ds = data['img_ds']
    train_dw = data['img_dw']

print(train_ls.shape, train_ds.shape, train_dw.shape)

img_height, img_width = train_ds.shape[1], train_ds.shape[2]
wave_len = train_dw.shape[1]
epochs = 3


# STEP 2.1 : BUILD MODEL

from tensorflow.keras import layers

tf.random.set_seed(6)

# Define branch A
modelA_input = layers.Input((img_height, img_width, 1))
modelA = layers.experimental.preprocessing.Rescaling(1./255)(modelA_input)
modelA = layers.Conv2D(16, 5, padding='same', activation='relu')(modelA)
modelA = layers.MaxPooling2D()(modelA)
modelA = layers.Conv2D(32, 5, padding='same', activation='relu')(modelA)
modelA = layers.MaxPooling2D()(modelA)
#modelA = layers.Conv2D(64, 5, padding='same', activation=tf.keras.layers.LeakyReLU(alpha=0.01))(modelA)
#modelA = layers.MaxPooling2D()(modelA)
modelA = layers.Conv2D(16, 5, padding='same', activation='relu')(modelA)
modelA = layers.MaxPooling2D()(modelA)
modelA = layers.Dropout(0.2)(modelA)
modelA = layers.Flatten()(modelA)

# Define branch B
modelB_input = layers.Input((wave_len, 1, 1))
modelB = layers.experimental.preprocessing.Rescaling(1./255)(modelB_input) 
modelB = layers.Flatten()(modelB)

# Join branches A + B = C
modelC = layers.Concatenate()([modelA, modelB])
modelC = layers.Dense(64, activation='tanh')(modelC)
modelC = layers.Dense(10)(modelC)

model = keras.Model(inputs=[modelA_input, modelB_input], outputs=modelC)

model.compile(optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy'])

model.summary()


# STEP 2.2 : TRAIN MODEL

#train_ds = tf.data.Dataset.from_tensor_slices((train_ds, train_ls))
#train_dw = tf.data.Dataset.from_tensor_slices((train_dw, train_ls))

#train_ds = train_ds.cache().batch(BATCH_SIZE)
#train_dw = train_ds.cache().batch(BATCH_SIZE) # prefetch

history = model.fit(
    x=[train_ds, train_dw],
    y=train_ls,
    validation_split=0.2,
    epochs=epochs,
    batch_size=64
)


# STEP 2.3 : CHECK FOR FITTING

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(epochs)

plt.figure(figsize=(8, 8))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')

plt.show(block=False)
plt.pause(2)
plt.close()


# TODO : confussion matrix

# STEP 2.4 : SAVE MODEL

model.save(const.dir_models)
'''


# STEP 3 : Check
'''
model = keras.models.load_model(const.dir_models)
model.summary()

img = np.array(PIL.Image.open("/Users/edison/Desktop/GeneralProjects/MROX/MLUX/liveTest/21694_3_8.jpg").convert('L'))
#cutsX = [107,153]; cutsY = [17,100] # 1's
#cutsX = [57,103]; cutsY = [17,100] # 10's
#cutsX = [7,53]; cutsY = [17,100] # 100's
cutsX = [57,103]; cutsY = [17,100] # 10's

img_ds = img[cutsY[0]:cutsY[1],cutsX[0]:cutsX[1]].astype(float)

img_ds = ssr.histo_standard(img_ds)

img_dw = np.reshape(ssr.waveFilt(img_ds), (cutsY[1] - cutsY[0] + cutsX[1] - cutsX[0], 1))
img_ds = np.expand_dims(img_ds, (0,3))
img_dw = np.expand_dims(img_dw, (0,3))

preds = model.predict([img_ds, img_dw])

print(preds)

score = tf.nn.softmax(preds[0])
class_names = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]

print("This image most likely belongs to {} with a {:.2f} percent confidence.".format(class_names[np.argmax(score)], 100 * np.max(score)))

#print(model.layers[-1].weights)
#print(model.layers[-1].bias.numpy())
#print(model.layers[-1].bias_initializer)

sys.exit()
'''

# STEP 4 : CONVERT MODEL TO LITE FORM
'''
# Convert the model to the TensorFlow Lite format without quantization
#converter = tf.lite.TFLiteConverter.from_saved_model(const.dir_models)
#model_no_quant_tflite = converter.convert()
#open(const.dir_model_tf_lite, "wb").write(model_no_quant_tflite)
#sys.exit()

model = tf.saved_model.load(const.dir_models)
concrete_func = model.signatures[tf.saved_model.DEFAULT_SERVING_SIGNATURE_DEF_KEY]
concrete_func.inputs[0].set_shape([None, 83, 46, 1])
concrete_func.inputs[1].set_shape([None, 129, 1, 1])
converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])

with np.load(const.dir_dataset_3unit) as data :
    train_ls = data['img_ls']
    train_ds = data['img_ds']
    train_dw = data['img_dw']

def representative_dataset():
    for i in range(500):
        yield([np.expand_dims(train_ds[i],(0,3)).astype(np.float32), np.expand_dims(train_dw[i],(0,3)).astype(np.float32)])

# Set the optimization flag.
converter.optimizations = [tf.lite.Optimize.OPTIMIZE_FOR_SIZE]
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = float
converter.inference_output_type = float

# Provide a representative dataset to ensure we quantize correctly.
converter.representative_dataset = representative_dataset

model_tflite = converter.convert()

open(const.dir_model_tf_lite, "wb").write(model_tflite)
'''

# STEP 5 : CHECK TFLITE

def predict_tflite(tflite_model):

    # Prepare data
    img = np.array(PIL.Image.open("/Users/edison/Desktop/GeneralProjects/MROX/MLUX/liveTest/capture.jpg").convert('L'))
    
    #cutsX = [107,153]; cutsY = [17,100] # 1's
    #cutsX = [57,103]; cutsY = [17,100] # 10's
    #cutsX = [7,53]; cutsY = [17,100] # 100's

    cutsX = [107,153]; cutsY = [17,100] # 1's
    img_ds = img[cutsY[0]:cutsY[1],cutsX[0]:cutsX[1]].astype(float)

    img_ds = ssr.histo_standard(img_ds)
    img_dw = np.reshape(ssr.waveFilt(img_ds), (cutsY[1] - cutsY[0] + cutsX[1] - cutsX[0], 1))

    img_ds = np.expand_dims(img_ds, (0,3))
    img_dw = np.expand_dims(img_dw, (0,3))

    # Initialize the TFLite interpreter
    interpreter = tf.lite.Interpreter(model_path=tflite_model)
    interpreter.allocate_tensors()

    input_details_a = interpreter.get_input_details()[0]
    input_details_b = interpreter.get_input_details()[1]
    output_details = interpreter.get_output_details()[0]

    img_ds = img_ds.astype(input_details_a["dtype"])
    img_dw = img_dw.astype(input_details_b["dtype"])

    print(img_ds.shape, img_dw.shape)

    # Invoke the interpreter
    interpreter.set_tensor(input_details_a["index"], img_ds)
    interpreter.set_tensor(input_details_b["index"], img_dw)
    interpreter.invoke()

    y_pred = interpreter.get_tensor(output_details["index"])[0]

    return y_pred

np.set_printoptions(linewidth=np.inf)
np.set_printoptions(threshold=np.inf)

preds = predict_tflite(const.dir_model_tf_lite)

score = tf.nn.softmax(preds)
class_names = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]

print("\n", score.numpy(), "\n")

print("This image most likely belongs to {} with a {:.2f} percent confidence.".format(class_names[np.argmax(score)], 100 * np.max(score)))

size_no_quant_tflite = os.path.getsize(const.dir_model_tf_lite)
print(size_no_quant_tflite)





print("Done")