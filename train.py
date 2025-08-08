import os
import tensorflow as tf 
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model 
from tensorflow.keras.layers import Dense,GlobalAveragePooling2D,BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

train="D:\\Waste Management\\garbage_classification"
test="D:\\Waste Management\\garbage_classification"

train_gen=ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)
test_gen=ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
    )

train_data=train_gen.flow_from_directory(
    train,
    # os.path.join(basedir,"train"),
    target_size=(224,224),
    class_mode="categorical",
    batch_size=32
    )

test_data=test_gen.flow_from_directory(
    # os.path.join(basedir,"train"),
    test,
    target_size=(224,224),
    class_mode="categorical",
    batch_size=32)

base_model=MobileNetV2(weights="imagenet",input_shape=(224,224,3),include_top=False)
base_model.trainable=False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(132, activation='relu')(x)
output=Dense(12,activation="softmax")(x)

modl = Model(inputs=base_model.inputs, outputs=output)

modl.compile(optimizer="Adam",
            loss="categorical_crossentropy",
            metrics=['accuracy'])

es=EarlyStopping(monitor="val_loss",patience=3,restore_best_weights=True)

modl.fit(train_data,
        epochs=1,
        validation_data=test_data,
        callbacks=[es]
)

base_model.trainable=True

for layers in base_model.layers[:-31]:
    layers.trainable=False

modl.compile(optimizer=Adam(1e-5),
        loss="categorical_crossentropy",metrics=['accuracy'])

modl.fit(train_data,
        validation_data=test_data,epochs=1,callbacks=[es])

modl.save("waste_management.h5")