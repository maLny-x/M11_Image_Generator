from flask import Flask, render_template, request, jsonify, send_from_directory
import os
from M11_Image_Gen import ImageGenerator

app = Flask(__name__)
gen = ImageGenerator()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    data = request.json
    try:
        model = data.get('model', 'sd_v1.5')
        prompt = data.get('prompt', 'A cool AI art')
        
        # Викликаємо твою логіку
        gen.generate_batch(model_key=model, prompt=prompt, num_images=1)
        
        # Знаходимо останню створену картинку в папці моделі
        folder = f"outputs/batch_{model}"
        files = os.listdir(folder)
        latest_file = max([os.path.join(folder, f) for f in files], key=os.path.getctime)
        
        # Повертаємо тільки ім'я файлу для відображення
        return jsonify({"status": "success", "image": f"batch_{model}/{os.path.basename(latest_file)}"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

# Дозволяємо Flask показувати картинки з папки outputs
@app.route('/outputs/<path:filename>')
def custom_static(filename):
    return send_from_directory('outputs', filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)