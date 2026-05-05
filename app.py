from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import numpy as np
from werkzeug.utils import secure_filename
from PIL import Image
from tensorflow.keras.models import load_model
from quantum_model import SimpleQNN
import joblib

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


try:
    capsnet_model = load_model("capsnet_model.h5")
    dbn_model = joblib.load("dbn_pipeline_model.pkl")
    sdae_model = load_model("sdae_classifier.h5")

    qnn_model = SimpleQNN(num_classes=4)
    qnn_model.load("qnn_weights.npy")

except Exception as e:
    print(f"Model Loading Error: {str(e)}")
    raise


CLASSES = [
    'Malignant ',
    'Benign',
    'Normal',
    'other'
]
NUM_CLASSES = len(CLASSES)


def preprocess_image(image_path):
    try:
        img = Image.open(image_path).convert('RGB').resize((128, 128))
        img_array = np.array(img, dtype=np.float32) / 255.0

        return {
            'capsnet': np.expand_dims(img_array, axis=0),
            'dbn': img_array.reshape(1, -1).astype(np.float64),
            'sdae': img_array.reshape(1, -1).astype(np.float32),
            'qnn': img_array.reshape(1, -1)[:, :4].astype(np.float32)
        }
    except Exception as e:
        print(f"Image Processing Error: {str(e)}")
        raise


@app.route('/analyze', methods=['POST'])
@app.route('/analyze', methods=['POST'])
def analyze():

    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    try:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        processed = preprocess_image(filepath)

        capsnet_pred = capsnet_model.predict(processed['capsnet'], verbose=0)[0]
        dbn_pred = dbn_model.predict_proba(processed['dbn'])[0]
        sdae_pred = sdae_model.predict(processed['sdae'], verbose=0)[0]
        qnn_pred = qnn_model.predict(processed['qnn'])[0]

        # 🔥 BUILD TERMINAL LOG STRING
        log_output = "\n================ Individual Model Outputs ================\n"

        for i in range(NUM_CLASSES):
            log_output += f"\nClass: {CLASSES[i]}"
            log_output += f"\n  CapsNet : {capsnet_pred[i]:.4f}"
            log_output += f"\n  DBN     : {dbn_pred[i]:.4f}"
            log_output += f"\n  SDAE    : {sdae_pred[i]:.4f}"
            log_output += f"\n  QNN     : {qnn_pred[i]:.4f}\n"

        log_output += "==========================================================\n"

        combined = [
            {
                'id': CLASSES[i].lower().replace(' ', '-'),
                'name': CLASSES[i],
                'probability': float(
                    (capsnet_pred[i] + dbn_pred[i] + sdae_pred[i] + qnn_pred[i]) / 4
                ),
                'color': ''
            }
            for i in range(NUM_CLASSES)
        ]

        log_output += "\nSuccessful Analysis:\n"
        for res in combined:
            log_output += f" - {res['name']}: {res['probability']:.2%}\n"

        print(log_output)  # still prints in terminal

        return jsonify({
            'predictions': combined,
            'log_output': log_output,   # 🔥 THIS IS THE KEY
            'processed_image_url': f"/uploads/{filename}"
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)


  