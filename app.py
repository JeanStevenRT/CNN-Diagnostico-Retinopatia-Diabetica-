import tensorflow as tf
from tensorflow.keras import layers, models
import os
import numpy as np
import cv2
import random 

# Parámetros de las imágenes
width = 224
height = 224

# 🔹 Usa ruta absoluta para evitar errores
base_dir = r'C:\Users\Steven\Desktop\PRETESIS\RD_two_class'
ruta_train = os.path.join(base_dir, 'train')
ruta_valid = os.path.join(base_dir, 'valid')  # Ajusta si es otra carpeta

# Cargando los datos de entrenamiento
train_x = []
train_y = []


for i in os.listdir(ruta_train):   # i = nombre de carpeta (ej. 'DR', 'No_DR')
    carpeta = os.path.join(ruta_train, i)
    for j in os.listdir(carpeta): # j = nombre de archivo (imagen)
        img_path = os.path.join(carpeta, j)
        img = cv2.imread(img_path)
        if img is not None:  # Validar que la imagen se cargue bien
            resized_image = cv2.resize(img, (width, height))
            train_x.append(resized_image)

            if i == 'DR':  # Clase 1
                train_y.append([0,1])
            else:          # Clase 0
                train_y.append([1,0])

# Convertimos a arrays de numpy
x_data = np.array(train_x, dtype="float32") / 255.0  # normalización
y_data = np.array(train_y, dtype="float32")

# Definición del modelo CNN
model = tf.keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(width, height, 3)),
    layers.MaxPooling2D(pool_size=(2,2)),
    
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(pool_size=(2,2)),
    
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(pool_size=(2,2)),
    
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(2, activation='sigmoid')
])

# Compilación del modelo
model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# Entrenamiento
epochs = 40  # puedes cambiar a 100 cuando funcione bien
model.fit(x_data, y_data, epochs=epochs, batch_size=32, validation_split=0.2)

# Guardar el modelo entrenado
model.save(os.path.join(base_dir, 'mimodelo.keras'))


model = tf.keras.models.load_model(os.path.join(base_dir, 'mimodelo.keras'))
img_path = os.path.join(base_dir, 'test','img_20.jpg')
my_image = cv2.imread(img_path)
if my_image is None:
    print("⚠️ No se encontró la imagen en:", img_path)
else:
    my_image = cv2.resize(my_image, (width, height))
    result = model.predict(np.array([my_image]))
    print(max(result))
    if result.argmax()==0:
        print("Ud no tiene Retinopatia Diabetica")
    else:
        print("Ud tiene Retinopatia Diabetica")
