from flask import Flask, render_template, request
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

app = Flask(__name__)

# Load pretrained BLIP model
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

@app.route('/', methods=['GET', 'POST'])
def index():
    caption = None

    if request.method == 'POST':
        file = request.files['image']
        image = Image.open(file).convert("RGB")

        # Process image
        inputs = processor(image, return_tensors="pt").to(device)

        # Generate caption
        output = model.generate(
            **inputs,
            max_length=30,
            num_beams=5,
            early_stopping=True
        )

        # Decode caption
        caption = processor.decode(output[0], skip_special_tokens=True)

    return render_template('index.html', caption=caption)

if __name__ == '__main__':
    app.run(debug=True)