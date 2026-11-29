"""Train the LSTM on standardised next-day returns. Early stopping uses the validation set only."""

import numpy as np
import tensorflow as tf
from keras import Input, Model, optimizers
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.layers import LSTM, Dense, Dropout

tf.keras.utils.set_random_seed(42)

X_train, y_train = np.load("data/X_train.npy"), np.load("data/y_train.npy")
X_val, y_val = np.load("data/X_val.npy"), np.load("data/y_val.npy")

inputs = Input(shape=X_train.shape[1:], name="lstm_input")
x = LSTM(32, name="lstm")(inputs)
x = Dropout(0.3)(x)
output = Dense(1, activation="linear", name="output")(x)

model = Model(inputs, output)
model.compile(optimizer=optimizers.Adam(learning_rate=5e-4), loss="mse")

model.fit(
    X_train, y_train,
    batch_size=64,
    epochs=200,
    validation_data=(X_val, y_val),
    shuffle=True,
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-5),
    ],
    verbose=2,
)

model.save("model.h5")
print("Saved model.h5")
