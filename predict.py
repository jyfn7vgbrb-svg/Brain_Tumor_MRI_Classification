import sys
import numpy as np
from tensorflow import keras

CLASS_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
IMG_SIZE = (224, 224)

model = keras.models.load_model('brain_tumor_model.keras')


def predict(path):
    img = keras.utils.load_img(path, target_size=IMG_SIZE)
    arr = keras.utils.img_to_array(img)[np.newaxis, ...]
    probs = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(probs))
    return CLASS_NAMES[idx], float(probs[idx])


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python predict.py <image_path>')
        sys.exit(1)
    label, confidence = predict(sys.argv[1])
    print(f'{label} ({confidence:.1%})')
