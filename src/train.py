import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def build_model(input_shape=(28,28,1), num_classes=10):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D((2,2)),
        Dropout(0.25),

        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def plot_history(history, outdir):
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.legend(); plt.title('Loss')
    plt.subplot(1,2,2)
    plt.plot(history.history['accuracy'], label='train_acc')
    plt.plot(history.history['val_accuracy'], label='val_acc')
    plt.legend(); plt.title('Accuracy')
    os.makedirs(outdir, exist_ok=True)
    plt.savefig(os.path.join(outdir, 'training_curves.png'))
    plt.close()


def main():
    # configuration
    BATCH_SIZE = 128
    EPOCHS = 20
    USE_AUG = True
    MODEL_DIR = 'models'
    PLOT_DIR = 'docs'

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # preprocess
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    x_train = x_train.reshape(-1,28,28,1)
    x_test = x_test.reshape(-1,28,28,1)
    y_train_cat = to_categorical(y_train, 10)
    y_test_cat = to_categorical(y_test, 10)

    model = build_model()

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True),
        ReduceLROnPlateau(factor=0.5, patience=3),
        ModelCheckpoint(os.path.join(MODEL_DIR, 'mnist_cnn.h5'), save_best_only=True)
    ]

    if USE_AUG:
        datagen = ImageDataGenerator(rotation_range=10, width_shift_range=0.1, height_shift_range=0.1)
        datagen.fit(x_train)
        history = model.fit(datagen.flow(x_train, y_train_cat, batch_size=BATCH_SIZE),
                            epochs=EPOCHS,
                            validation_data=(x_test, y_test_cat),
                            callbacks=callbacks)
    else:
        history = model.fit(x_train, y_train_cat,
                            batch_size=BATCH_SIZE,
                            epochs=EPOCHS,
                            validation_split=0.1,
                            callbacks=callbacks)

    # save final model copy and plot training curves
    model.save(os.path.join(MODEL_DIR, 'mnist_cnn_final.h5'))
    plot_history(history, PLOT_DIR)

    test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}, Test loss: {test_loss:.4f}")


if __name__ == '__main__':
    main()