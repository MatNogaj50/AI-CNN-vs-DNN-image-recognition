"""
Task: Multi-class classification (choose 10 types from fruits-360_100x100). 
Apply DNN- and CNN-based image classification 
Evaluate and compare performances of the algorithms (accuracy score for test data, loss and accuracy evolution during training etc.) 
"""


import tensorflow as tf
import numpy as np
from pathlib import Path
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D, BatchNormalization, Rescaling, RandomFlip, RandomRotation, RandomZoom, RandomContrast, GaussianNoise
from keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

# adjust the path to your local directory where the dataset is stored
base = Path(r"C:\Users\Mateusz\.cache\kagglehub\datasets\moltean\fruits\versions\94\fruits-360_100x100\fruits-360")

train_dir = base / "Training"
test_dir = base / "Test"

classes = ['Apple 6', 'Apple 11', 'Apple 7', 'Apple 8', 'Apple 9', 'Apple 12', 'Apple 13', 'Apple 14', 'Apple 17', 'Apple 18']

train_dataset = tf.keras.utils.image_dataset_from_directory(train_dir, validation_split=0.2, subset="training", seed = 50, image_size=(100, 100), batch_size=64, class_names=classes)

val_dataset = tf.keras.utils.image_dataset_from_directory(train_dir, validation_split=0.2, subset="validation", seed = 50, image_size=(100, 100), batch_size=64, class_names=classes)

test_dataset = tf.keras.utils.image_dataset_from_directory(test_dir, image_size=(100, 100), batch_size=64, shuffle=False, class_names=classes)

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().shuffle(1000).prefetch(AUTOTUNE)
val_dataset = val_dataset.cache().prefetch(AUTOTUNE)
test_dataset = test_dataset.cache().prefetch(AUTOTUNE)

early_stop = EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True)


data_augmentation = tf.keras.Sequential([
  RandomFlip("horizontal_and_vertical"),
  RandomRotation(0.2),
  RandomZoom(0.2),
  RandomContrast(0.2),
  GaussianNoise(0.025),
])

#CNN

model = Sequential()
model.add(tf.keras.layers.Rescaling(1./255, input_shape=(100,100,3)))
model.add(data_augmentation)

model.add(Conv2D(16, (3,3), activation='relu', padding='same'))
model.add(BatchNormalization(axis=-1))

model.add(Conv2D(16, (3,3), activation='relu', padding='same'))
model.add(BatchNormalization(axis=-1))

model.add(MaxPooling2D(pool_size=(2, 2)))
#model.add(Dropout(0.3))

model.add(Conv2D(32, (3,3), activation='relu', padding='same'))
model.add(BatchNormalization(axis=-1))

model.add(Conv2D(32, (3,3), activation='relu', padding='same' ))
model.add(BatchNormalization(axis=-1))


model.add(MaxPooling2D(pool_size=(2, 2)))
#model.add(Dropout(0.3))

model.add(Flatten())
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(10, activation='softmax'))

model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(learning_rate=0.0001), metrics=['accuracy'])

history = model.fit(train_dataset, validation_data=val_dataset, epochs=30, verbose=1, callbacks=[early_stop])
model.summary()


score = model.evaluate(test_dataset, verbose=0)

fig = plt.figure()
plt.plot(history.history['accuracy'],'r', label='train')
plt.plot(history.history['val_accuracy'],'g', label='validation')
plt.xlabel("num of epochs")
plt.title("CNN accuracy")
plt.legend()
plt.show()

fig = plt.figure()
plt.plot(history.history['loss'],'r', label='train')
plt.plot(history.history['val_loss'],'g', label='validation')
plt.xlabel("num of epochs")
plt.title("CNN loss function")
plt.legend()
plt.show()




#DNN

model2 = Sequential()
model2.add(tf.keras.layers.Rescaling(1./255, input_shape=(100,100,3)))
model2.add(data_augmentation)
model2.add(Flatten())

model2.add(Dense(512, activation='relu', kernel_initializer='he_normal'))
model2.add(BatchNormalization(axis=-1))
model2.add(Dropout(0.5))

model2.add(Dense(512, activation='relu', kernel_initializer='he_normal'))
model2.add(BatchNormalization(axis=-1))
model2.add(Dropout(0.5))

model2.add(Dense(256, activation='relu', kernel_initializer='he_normal'))
model2.add(BatchNormalization(axis=-1))
model2.add(Dropout(0.5))

model2.add(Dense(256, activation='relu', kernel_initializer='he_normal'))
model2.add(BatchNormalization(axis=-1))
model2.add(Dropout(0.5))

model2.add(Dense(128, activation='relu', kernel_initializer='he_normal'))
model2.add(BatchNormalization(axis=-1))
model2.add(Dropout(0.5))

model2.add(Dense(128, activation='relu', kernel_initializer='he_normal'))
model2.add(BatchNormalization(axis=-1))
model2.add(Dropout(0.5))

model2.add(Dense(10, activation='softmax'))

model2.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])

history2 = model2.fit(train_dataset, validation_data=val_dataset, epochs=30, verbose=1)

model2.summary()


score2 = model2.evaluate(test_dataset, verbose=0)



fig = plt.figure()
plt.plot(history2.history['accuracy'],'r', label='train')
plt.plot(history2.history['val_accuracy'],'g', label='validation')
plt.xlabel("num of epochs")
plt.title("DNN accuracy")
plt.show()

fig = plt.figure()
plt.plot(history2.history['loss'],'r', label='train')
plt.plot(history2.history['val_loss'],'g', label='validation')
plt.xlabel("num of epochs")
plt.title("DNN loss function")
plt.show()


true_labels = []
for images, labels in test_dataset:
    true_labels.extend(labels.numpy())

predictions = model.predict(test_dataset)
predictions2 = model2.predict(test_dataset)
pred = np.argmax(predictions, axis =1)
pred2 = np.argmax(predictions2, axis =1)

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score

print('CNN loss function:', score[0])
print('CNN acc v1: ', accuracy_score(true_labels, pred))
print('CNN acc v2:', score[1])
print('DNN loss function:', score2[0])
print('DNN acc v1: ', accuracy_score(true_labels, pred2))
print('DNN acc v2:', score2[1])

fig = plt.figure()
ax = fig.add_subplot(1, 2, 1 )

cm = confusion_matrix(true_labels, pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
disp.plot(xticks_rotation=45, ax = ax)
ax.set_title("CNN confusion matrix")


ax = fig.add_subplot(1, 2, 2 )


cm2 = confusion_matrix(true_labels, pred2)
disp = ConfusionMatrixDisplay(confusion_matrix=cm2, display_labels=classes)
disp.plot(xticks_rotation=45, ax = ax)
ax.set_title("DNN confusion matrix")
plt.show()


from keras_visualizer import visualizer
visualizer(model, file_name='CNNvis', file_format="png", view=True, settings=None)
visualizer(model2, file_name='DNNvis', file_format="png", view=True, settings=None)
