#Imported required libraries
from keras.models
import model_from_json
import numpy as np
from keras.preprocessing import image

#Load the trained model
json_file = open('model.json', 'r')
loaded_model_json = json_file.read()
json_file.close()
model = model_from_json(loaded_model_json)
model.load_weights('model.weights.h5')
print('Loaded model from disk')

#Function to classify images
def classify(img_file):
    img_name = img_file                                 #Store img path
    test_img = image.load_img(img_name, target_size = (64,64))     

    test_img = image.img_to_array(test_img)             #Convert img to numpy array
    test_img = test_img / 255.0                         #Normalize pixel values (0 - 255 -> 0-1)
    test_img = np.expand_dims(test_img, axis=0)
    result = model.predict(test_img)                    #Predict class probabilities
    arr = np.array(result[0])                           #Prediction result into array
    print('ARRAY', arr)                                 #Print values
    maxx = np.amax(arr)                                 #Highest probability
    max_prob = arr.argmax(axis = 0)                     #Index No.
    max_prob = max_prob + 1                             #Convert 0 based to 1 based
    classes = classes = ['Pepper__bell___Bacterial_spot','Pepper__bell___healthy','Potato___Early_blight','Potato___Late_blight','Potato___healthy',
'Tomato_Bacterial_spot','Tomato_Early_blight','Tomato_Late_blight','Tomato_Leaf_Mold',
'Tomato_Septoria_leaf_spot','Tomato_Spider_mites_Two_spotted_spider_mite','Tomato__Target_Spot',
'Tomato__Tomato_YellowLeaf__Curl_Virus','Tomato__Tomato_mosaic_virus','Tomato_healthy']
    result = classes[max_prob - 1]                      #Maps predicted class
    print('Img_name', img_name,'RESULT',result)         #Prints final prediction


#Load test images from folder
import os
path = r"test"
files = []                   #Empty list
# r - root, d - directories, f - files
for r, d, f in os.walk(path):
    for file in f:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            files.append(os.path.join(r, file))

for f in files:
    classify(f)
    print('\n')
