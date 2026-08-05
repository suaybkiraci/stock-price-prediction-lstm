from keras.models import Model
from keras.layers import Dense, Dropout, LSTM, Input, Activation
import tensorflow as tf
from keras import optimizers
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np

X_train = np.load("data/X_train.npy")
X_test = np.load("data/X_test.npy")
y_train = np.load("data/y_train.npy")
y_test = np.load("data/y_test.npy")
n_features = int(np.load("data/n_features.npy"))

lstm_input = Input(shape=(10, n_features), name="lstm_input")
x = LSTM(128, return_sequences=True, name="lstm_1")(lstm_input)
x = Dropout(0.2)(x)
x = LSTM(64, name="lstm_2")(x)
x = Dropout(0.2)(x)
x = Dense(32, activation="relu", name="dense_1")(x)
output = Dense(1, activation="linear", name="output")(x)

model = Model(inputs=lstm_input, outputs=output)
model.compile(
    optimizer=optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.Huber(delta=1.0),
)

model.fit(
    X_train, y_train,
    batch_size=32,
    epochs=150,
    validation_data=(X_test, y_test),
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=25, min_delta=1e-5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6),
    ],
)

model.save("model.h5")
