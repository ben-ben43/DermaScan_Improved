import os
import torch
from torchvision import transforms, models
import torch.nn as nn
from flask import Flask, request, jsonify, render_template
from PIL import Image
import io

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# --- Configuration ---
device = torch.device("cpu") # Inference on CPU is fine
model_path = 'best_model.pth'

# Class mapping based on our training data
class_names = ['Cancer', 'Not Cancer', 'Potential Cancer']

# Define risk mapping colors for frontend
risk_colors = {
    'Cancer': '#dc3545',          # Red
    'Potential Cancer': '#ffc107', # Yellow
    'Not Cancer': '#28a745'        # Green
}

# --- Load Model ---
# Initialize the model structure
weights = models.EfficientNet_B3_Weights.DEFAULT
model = models.efficientnet_b3(weights=weights)
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(num_ftrs, len(class_names))
)

# Load saved weights if they exist (will fail gracefully if not trained yet)
try:
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        class_names = checkpoint.get('class_names', class_names)
        print("Model loaded successfully.")
    else:
        print(f"Warning: {model_path} not found. Ensure model is trained.")
except Exception as e:
    print(f"Error loading model: {str(e)}")

model.eval()

# --- Preprocessing Pipeline ---
# Same as validation transforms
predict_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict_image(image_bytes):
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        tensor = predict_transforms(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            raw_logits = model(tensor)
            
            # Use raw unscaled logits for true probabilities
            TEMPERATURE = 1.0 
            scaled_logits = raw_logits / TEMPERATURE
            
            probabilities = torch.nn.functional.softmax(scaled_logits, dim=1)[0]
            
            # Get the top prediction
            top_prob, top_class_idx = torch.max(probabilities, dim=0)
            predicted_class = class_names[top_class_idx.item()]
            
            # Format ALL probabilities for the frontend bar chart
            probs_dict = {
                class_names[i]: float(probabilities[i]) 
                for i in range(len(class_names))
            }
            
            return {
                'prediction': predicted_class,
                'confidence': float(top_prob),
                'risk_color': risk_colors.get(predicted_class, '#6c757d'),
                'all_probabilities': probs_dict
            }
    except Exception as e:
        return {'error': str(e)}

# --- Routes ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
        
    if file:
        img_bytes = file.read()
        
        # Save for display in the UI
        filename = "latest_upload.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        with open(filepath, 'wb') as f:
            f.write(img_bytes)
            
        # Run prediction
        result = predict_image(img_bytes)
        result['image_url'] = f'/static/uploads/{filename}'
        
        return jsonify(result)

import urllib.request
import base64
from flask import Response

@app.route('/proxy-image', methods=['POST'])
def proxy_image():
    data = request.json
    url = data.get('url')
    if not url:
        return jsonify({'error': 'No URL provided'}), 400
        
    try:
        # Check if it's a base64 encoded data URI (common in Google Images)
        if url.startswith('data:image'):
            # format -> data:image/jpeg;base64,/9j/4AAQSkZJ...
            header, encoded = url.split(',', 1)
            img_data = base64.b64decode(encoded)
            mime_type = header.split(';')[0].split(':')[1]
            return Response(img_data, mimetype=mime_type)
            
        # Standard URL fetch with spoofed browser headers
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Referer': 'https://www.google.com/'
        }
        
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req) as response:
            img_data = response.read()
            return Response(img_data, mimetype=response.headers.get('Content-Type', 'image/jpeg'))
            
    except Exception as e:
        print(f"Proxy fetch error for URL {url[:50]}... : {str(e)}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
