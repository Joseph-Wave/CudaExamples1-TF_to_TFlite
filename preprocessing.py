
import numpy as np

def normalize8 (X, mode) :
    X1 = X.astype(float)
    max_v_x = np.max(X1)
    min_v_x = np.min(X1)
    return np.ceil( 255 * (X1 - min_v_x) / (max_v_x - min_v_x)) if mode else (X1 - min_v_x) / (max_v_x - min_v_x)

def map_m (x, in_min, in_max, out_min, out_max) :
    return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min

def normalize_m (img_d, minq, maxq) :
    nmax = np.max(img_d)
    nmin = np.min(img_d)

    for i in range(0, img_d.shape[0]):
        for j in range(0, img_d.shape[1]):
            img_d[i,j] = map_m(img_d[i,j], nmin, nmax, minq, maxq)

    return img_d

def normalize_a (img_d, nmin, nmax, minq, maxq) :
    for i in range(0, img_d.shape[0]):
        for j in range(0, img_d.shape[1]):
            img_d[i,j] = map_m(img_d[i,j], nmin, nmax, minq, maxq)

    return img_d

def imfilter4 (X, F) :
    h, w = X.shape
    X1 = np.zeros((h+h-1, w+w))

    OriginalStartIndexV = int(np.floor(h/2))
    OriginalStartIndexH = int(np.floor(w/2))

    for i in range(h) :
        for j in range(w) :
            X1[OriginalStartIndexV + i, OriginalStartIndexH + j] = X[i,j]

    for i in range(OriginalStartIndexH) :
        for j in range(h) :
            X1[j + OriginalStartIndexV, i] = X[j,0]

    for i in range(OriginalStartIndexH + w, w + w) :
        for j in range(h) :
            X1[j + OriginalStartIndexV, i] = X[j,w-1]

    X1temp = X1[OriginalStartIndexV, :]

    for i in range(OriginalStartIndexV) :
        X1[i,:] = X1temp

    X1temp = X1[OriginalStartIndexV + h - 1, :]

    for i in range(OriginalStartIndexV + h, h + h - 1) :
        X1[i,:] = X1temp

    F1 = np.empty((h, w))
    h1, w1 = F.shape

    for i in range(h) : # Here is where the time is wasted, cython
        for j in range(w) :
            summ = 0
            for p in range(h1) : 
                for q in range(w1) :
                    summ += X1[i + p, j + q] * F[p,q]
            F1[i,j] = summ

    return F1

def single_scale_retinex (X, hsiz = 10) :
    a, b = X.shape
    cent = np.ceil(a/2)

    X1 = normalize8(X, True) + 0.01 # For log operation

    # Filter construction

    filt = np.empty(X.shape)
    summ = 0
    for i in range(a) :
        for j in range(b) :
            radius = (cent-(i+1))*(cent-(i+1)) + (cent-(j+1))*(cent-(j+1))
            filt[i,j] = np.exp(-radius / (hsiz*hsiz))
            summ += filt[i,j]
    filt /= summ

    Z = imfilter4(X1, filt)
    Z = np.ceil(Z)

    if np.sum(Z == 0) != 0 :
        for i in Z :
            if Z[i] == 0 :
                Z[i] = 0.01
    
    R = np.log(X1) - np.log(Z)

    return R

def histtruncate (im, lHistCut, uHistCut) :

    im = normalize8(im, False)
    m = np.prod(im.shape)
    
    sortv = np.reshape(im, m, order='F')
    sortv = np.sort(sortv)
    sortv = np.concatenate((sortv[0], sortv, sortv[m-1]), axis=None)
    
    x = np.arange(0.5, m, 1, float)
    x = 100 * x / m
    x = np.concatenate((0,x,100), axis=None)

    # Interpolate to find grey values at desired percentage levels

    def interp8 (x, y, val) :
        h = np.prod(x.shape)
        index1 = 0; index2 = 0

        for i in range(h) :
            if x[i] > val :
                index1 = i - 1
                break

        for i in range(h-1, -1, -1) :
            if x[i] < val :
                index2 = i + 1
                break

        if index1 == index2 : index2 += 1 # Avoid a zero division

        # Do the y = y1 + (x - x1) * (y2 - y1) / (x2 - x1)
        return y[index1] + (val - x[index1]) * (y[index2] - y[index1]) / (x[index2] - x[index1])

    def imadjust16 (rsc, in1, in2, out1, out2) :
        h, w = rsc.shape
        dst = np.empty((h,w))

        scale = (out2-out1) / (in2-in1)

        for i in range(h) :
            for j in range(w) :
                
                vs = rsc[i,j] - in1
                if vs < 0 :
                    vs = 0
                
                vd = vs * scale + out1
                if vd > out2 :
                    vd = out2

                if vd > 1 :
                    vd = 1
                elif vd < 0 :
                    vd = 0
                
                dst[i,j] = vd

        return dst

    return imadjust16(im, interp8(x, sortv, lHistCut), interp8(x, sortv, 100 - uHistCut), 0, 1)


def histo_standard (img_d) :
    img_d = normalize_a(img_d, 0, 255, 0, 1)
    img_d = histtruncate(img_d, 60, 0)
    img_d = np.trunc(normalize_m(img_d, 0, 255))
    return img_d

def waveFilt (img, monolimit = 25) :
    fY = img.shape[0]; filtY = np.zeros((fY,2))
    fX = img.shape[1]; filtX = np.zeros((fX,2))

    filtY[:,1] = img[:,0]
    for i in range(fX) :
        lif = img[:,i]
        for j in range(fY) :
            if np.abs(lif[j] - filtY[j,1]) > monolimit: # Y
                filtY[j,0] += 3
                filtY[j,1] = lif[j]

    filtX[:,1] = img[0,:]
    for i in range(fY) :
        lif = img[i,:]
        for j in range(fX) :
            if np.abs(lif[j] - filtX[j,1]) > monolimit: # X
                filtX[j,0] += 3
                filtX[j,1] = lif[j]

    return np.concatenate((filtY[:,0], filtX[:,0]), axis=0)

import PIL
import constants as const

from tensorflow import keras

def formatStuff (data_path, cutsY, cutsX) :
    dX = cutsX[1]-cutsX[0]
    dY = cutsY[1]-cutsY[0]

    dir_images = list(data_path.glob('*.jpg'))

    print("Dataset length: ", len(dir_images))

    img_ls = np.empty(len(dir_images))
    img_ds = np.empty((len(dir_images), dY, dX))
    img_dw = np.empty((len(dir_images), dY + dX, 1))

    datagen = keras.preprocessing.image.ImageDataGenerator( 
        rotation_range=5,
        width_shift_range=0.08,
        height_shift_range=0.08)

    image_errors = 0
    old_img = np.empty((dY, dX))

    for indx, path in enumerate(dir_images) :

        label, _ = const.getLabelByName(path)

        try :
            img = np.array(PIL.Image.open(path).convert('L'))
            old_img = img
        except :
            img = old_img
            image_errors += 1

        img = img[cutsY[0]:cutsY[1],cutsX[0]:cutsX[1]]

        img = np.expand_dims(img, (0,3))            # add augmented data
        itasd = datagen.flow(img, batch_size=1)
        img = itasd[0].astype('uint8')
        img = np.squeeze(img, (0,3))

        img_ls[indx] = int(label)
        img_ds[indx,:,:] = img
        img_dw[indx,:] = np.reshape(waveFilt(img), (dX + dY, 1))
        
        const.progress(indx, len(dir_images), "Formating")

    print("Loading errors: ", image_errors)

    return img_ds, img_dw, img_ls
    
