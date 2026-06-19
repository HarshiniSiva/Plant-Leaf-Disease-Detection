"""
Plant Leaf Disease Detection - Model Training

Description:
This program builds and trains a Convolutional Neural Network (CNN)
to classify plant leaf diseases into 15 categories using image data.
The trained model architecture and weights are saved for later prediction.
"""

# Import required libraries
from keras.models import Sequential
from keras.layers import Conv2D
from keras.layers import MaxPooling2D
from keras.layers import Dropout
from keras.layers import Flatten
from keras.layers import Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.layers import BatchNormalization


# Build CNN model
model = Sequential()                                     # Initialize Sequential model

# First Convolution + Pooling + Batch Normalization layer
model.add(Conv2D(16, kernel_size = (3, 3), input_shape = (64, 64, 3), activation = 'relu'))
model.add(MaxPooling2D(pool_size = (2, 2)))
model.add(BatchNormalization())

# Second Convolution block
model.add(Conv2D(32, kernel_size = (3, 3), activation = 'relu'))
model.add(MaxPooling2D(pool_size = (2, 2)))
model.add(BatchNormalization())

# Third Convolution block
model.add(Conv2D(64, kernel_size = (3, 3), activation = 'relu'))
model.add(MaxPooling2D(pool_size = (2, 2)))
model.add(BatchNormalization())

# Fourth Convolution block
model.add(Conv2D(64, kernel_size = (3, 3), activation = 'relu'))
model.add(MaxPooling2D(pool_size = (2, 2)))
model.add(BatchNormalization())

# Dropout to reduce overfitting
model.add(Dropout(0.5))

# Flatten feature maps into 1D vector
model.add(Flatten())

# Fully connected hidden layer
model.add(Dense(150, activation = 'relu'))

# Output layer for 15 classes
model.add(Dense(15, activation = 'softmax'))
model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])

# Data Augmentation for Training Set
train_datagen = ImageDataGenerator(rescale = 1./255,
                               width_shift_range=0.2,
                               height_shift_range=0.2,  
                               zoom_range = 0.3,
                               horizontal_flip = True)

val_datagen = ImageDataGenerator(rescale = 1./255)

# Load Training Dataset
training_set = train_datagen.flow_from_directory(r'train',
                                                 target_size = (64,64 ),
                                                 batch_size = 32,
                                                 class_mode = 'categorical')
# Print class label mapping
print(training_set.class_indices)

# Load Validation Dataset
val_set = val_datagen.flow_from_directory(r'val',
                                                 target_size = (64, 64),
                                                 batch_size = 32,
                                                 class_mode = 'categorical')

# Print validation class mapping
print(val_set.class_indices)

# Display dataset size
print("Training samples:", training_set.samples)
print("Validation samples:", val_set.samples)

# Early stopping prevents overtraining
# Model checkpoint saves best model
callback_list = [
    EarlyStopping(monitor = 'val_loss', patience = 10),
    ModelCheckpoint(filepath='model.h5', monitor='val_loss', save_best_only=True, verbose=1)]

# Train Model
model.fit(
    training_set,
    epochs=7,
    validation_data=val_set,
    callbacks=callback_list
)

# Save Model
model_json = model.to_json()
with open ('model.json','w') as json_file:
    json_file.write(model_json)                    # Save model architecture to JSON file
model.save_weights('model.weights.h5')             # Save trained weights separately
print('Saved model to Disk')
