import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from quantum_model import SimpleQNN

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32

datagen = ImageDataGenerator(rescale=1./255)

train_generator = datagen.flow_from_directory(
    "data/train",
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

qnn = SimpleQNN(num_classes=4)
print("Training QNN (random weights for demo)...")


batch_x, batch_y = next(train_generator)
batch_x_flat = batch_x.reshape(batch_x.shape[0], -1)
batch_x_small = batch_x_flat[:, :4]

preds = qnn.predict(batch_x_small)

print("Sample QNN predictions:")
print(preds[:3])
print("Breaker")
qnn.save("qnn_weights.npy")
print("QNN weights saved.")