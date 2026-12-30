import io
import base64
import torch
from flask import Flask, render_template_string, request
from model import ConditionalVAE
from postprocess import clean_pixel_art

app = Flask(__name__)
DEVICE = torch.device("cpu")
LATENT_DIM = 8
NUM_CLASSES = 3

model = ConditionalVAE(latent_dim=LATENT_DIM, num_classes=NUM_CLASSES, enforce_symmetry=True).to(DEVICE)
model.load_state_dict(torch.load("checkpoints/pixelforge_emoji_128.pth", map_location=DEVICE))
model.eval()

CATEGORY_NAMES = {
    0: "Felici & Amorevoli",
    1: "Tristi, Arrabbiate & Paura",
    2: "Sorprese, Cool & Strane"
}

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="it">
<head>
    <meta charset="UTF-8">
    <title>PixelForge AI - Emoji Generator 128x128</title>
    <style>
        body { font-family: 'Segoe UI', sans-serif; background: #141416; color: #f1f1f3; text-align: center; padding: 30px; }
        h1 { color: #ffffff; margin-bottom: 5px; letter-spacing: -0.5px; }
        p.sub { color: #8c8c96; margin-bottom: 25px; }
        .controls { background: #1f1f23; padding: 20px; border-radius: 12px; display: inline-block; margin-bottom: 30px; border: 1px solid #2e2e34; }
        select, input, button { padding: 10px 14px; font-size: 14px; border-radius: 8px; border: none; margin: 5px; }
        select { background: #2c2c32; color: #f1f1f3; cursor: pointer; }
        button { background: #2563eb; color: #ffffff; font-weight: 600; cursor: pointer; }
        button:hover { background: #1d4ed8; }
        .grid { display: grid; grid-template-columns: repeat(4, 165px); gap: 20px; justify-content: center; margin-top: 20px; }
        .card { background: #1f1f23; padding: 15px; border-radius: 12px; border: 1px solid #2e2e34; }
        .card img { width: 128px; height: 128px; image-rendering: pixelated; background-image: linear-gradient(45deg, #28282e 25%, transparent 25%), linear-gradient(-45deg, #28282e 25%, transparent 25%), linear-gradient(45deg, transparent 75%, #28282e 75%), linear-gradient(-45deg, transparent 75%, #28282e 75%); background-size: 16px 16px; border-radius: 6px; }
        .dl-btn { display: inline-block; margin-top: 10px; padding: 6px 12px; background: #2c2c32; color: #e4e4e7; text-decoration: none; border-radius: 6px; font-size: 12px; font-weight: 600; border: 1px solid #3f3f46; }
        .dl-btn:hover { background: #3f3f46; color: #ffffff; }
    </style>
</head>
<body>
    <h1>PixelForge AI — Emoji Edition</h1>
    <p class="sub">Generatore neurale di emoji pixel art 128x128 RGBA (PyTorch Conditional VAE)</p>
    
    <form method="POST" class="controls">
        <label>Espressione:</label>
        <select name="category">
            {% for id, name in categories.items() %}
                <option value="{{ id }}" {% if id == selected_cat %}selected{% endif %}>{{ name }}</option>
            {% endfor %}
        </select>

        <label>Filtro / Palette:</label>
        <select name="colors">
            <option value="0" {% if colors == 0 %}selected{% endif %}>Grezza (Senza Post-Process)</option>
            <option value="16" {% if colors == 16 %}selected{% endif %}>16 Colori (Pixel Art)</option>
            <option value="32" {% if colors == 32 %}selected{% endif %}>32 Colori (Pulita)</option>
            <option value="64" {% if colors == 64 %}selected{% endif %}>64 Colori (Morbida)</option>
        </select>

        <label>Creatività (<span id="c-val">{{ creativity }}</span>):</label>
        <input type="range" name="creativity" min="0.3" max="1.0" step="0.05" value="{{ creativity }}" oninput="document.getElementById('c-val').innerText = this.value">

        <button type="submit">Genera Emoji</button>
    </form>

    <div class="grid">
        {% for img_b64 in sprites %}
        <div class="card">
            <img src="data:image/png;base64,{{ img_b64 }}" alt="Emoji 128x128">
            <br>
            <a class="dl-btn" href="data:image/png;base64,{{ img_b64 }}" download="emoji_128x128_{{ loop.index }}.png">Scarica PNG</a>
        </div>
        {% endfor %}
    </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    selected_cat = int(request.form.get("category", 0))
    colors = int(request.form.get("colors", 32))
    creativity = float(request.form.get("creativity", 0.55))

    with torch.no_grad():
        z = torch.randn(12, LATENT_DIM, device=DEVICE) * creativity
        labels = torch.full((12,), selected_cat, dtype=torch.long, device=DEVICE)
        generated = model.decode(z, labels)

    sprites_b64 = []
    for tensor_img in generated:
        clean_img = clean_pixel_art(tensor_img, num_colors=colors)
        buf = io.BytesIO()
        clean_img.save(buf, format="PNG")
        sprites_b64.append(base64.b64encode(buf.getvalue()).decode("utf-8"))

    return render_template_string(
        HTML_TEMPLATE,
        categories=CATEGORY_NAMES,
        selected_cat=selected_cat,
        colors=colors,
        creativity=creativity,
        sprites=sprites_b64
    )

if __name__ == "__main__":
    app.run(debug=True)
