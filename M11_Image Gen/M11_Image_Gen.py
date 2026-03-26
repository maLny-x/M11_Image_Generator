import os
import json
import time
import torch
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from diffusers import (
    StableDiffusionPipeline, 
    StableDiffusionXLPipeline, 
    StableDiffusionImg2ImgPipeline
)

class ImageGenerator:
    def __init__(self, config_path="config.json"):
        self.config_path = config_path
        self.config = self.load_config()
        
        # Авто-вибір пристрою (CUDA для твоєї RTX 4060)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[INFO] Пристрій: {self.device.upper()}")
        
        # Конфіг моделей (Завдання 1)
        self.MODELS_CONFIG = {
            "sd_v1.5": {
                "id": "runwayml/stable-diffusion-v1-5",
                "pipeline": StableDiffusionPipeline,
                "default_size": 512
            },
            "sdxl": { 
                "id": "stabilityai/stable-diffusion-xl-base-1.0",
                "pipeline": StableDiffusionXLPipeline,
                "default_size": 1024
            }
        }
        
        self.loaded_models = {}
        self.output_dir = Path("outputs")
        self.output_dir.mkdir(exist_ok=True)

    # --- СИСТЕМА КОНФІГУРАЦІЇ (Завдання 3) ---
    def load_config(self):
        default = {
            "default_steps": 25, "default_guidance": 7.5,
            "default_width": 512, "default_height": 512,
            "output_format": "png"
        }
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r') as f: return json.load(f)
        self.save_config(default); return default

    def save_config(self, data=None):
        with open(self.config_path, 'w') as f: json.dump(data or self.config, f, indent=4)

    # --- РОЗУМНЕ ЗАВАНТАЖЕННЯ МОДЕЛЕЙ ---
    def load_model(self, model_key, pipe_type):
        key = f"{model_key}_{pipe_type.__name__}"
        if key not in self.loaded_models:
            print(f"[INFO] Завантаження {model_key} ({pipe_type.__name__})...")
            # variant="fp16" економить VRAM
            pipe = pipe_type.from_pretrained(
                self.MODELS_CONFIG[model_key]["id"], 
                torch_dtype=torch.float16, use_safetensors=True
            ).to(self.device)
            self.loaded_models[key] = pipe
        return self.loaded_models[key]

    # --- BATCH ГЕНЕРАЦІЯ (Завдання 2) ---
    def generate_batch(self, model_key, prompt, num_images=2, seed=None):
        pipe = self.load_model(model_key, self.MODELS_CONFIG[model_key]["pipeline"])
        size = self.MODELS_CONFIG[model_key]["default_size"]
        
        folder = self.output_dir / f"batch_{model_key}"
        folder.mkdir(exist_ok=True)
        
        for i in tqdm(range(num_images), desc=f"Batch {model_key}"):
            current_seed = seed if seed else torch.randint(0, 10**6, (1,)).item()
            image = pipe(
                prompt=prompt, 
                num_inference_steps=self.config["default_steps"],
                width=size, height=size,
                generator=torch.Generator(self.device).manual_seed(current_seed)
            ).images[0]
            image.save(folder / f"img_{i}_{current_seed}.{self.config['output_format']}")
        print(f"[УСПІХ] Результати в {folder}")

    # --- IMAGE-TO-IMAGE (Завдання 4) ---
    def generate_img2img(self, model_key, img_path, prompt, strength=0.7):
        if not os.path.exists(img_path): return print(f"[Err] Немає файлу {img_path}")
        
        pipe = self.load_model(model_key, StableDiffusionImg2ImgPipeline)
        init_img = Image.open(img_path).convert("RGB").resize((512, 512))
        
        image = pipe(prompt=prompt, image=init_img, strength=strength).images[0]
        
        out = self.output_dir / "img2img"
        out.mkdir(exist_ok=True)
        image.save(out / f"mod_{Path(img_path).name}")
        print(f"[УСПІХ] Img2Img збережено в {out}")

    # --- ШАБЛОНИ (Завдання 6) ---
    def generate_from_template(self, model_key, template_name, vars):
        with open("prompts.json", 'r') as f:
            tmpl = json.load(f)["templates"].get(template_name)
        if tmpl:
            self.generate_batch(model_key, tmpl.format(**vars), num_images=1)
        else: print(f"[Err] Шаблон {template_name} не знайдено")

    # --- HTML ПОРІВНЯННЯ (Завдання 5) ---
    def compare_models(self, prompt, seed=777):
        print(f"\n[INFO] Порівняння моделей для: {prompt}")
        comp_dir = self.output_dir / "comparisons"
        comp_dir.mkdir(exist_ok=True)
        
        results = []
        for mk in ["sd_v1.5", "sdxl"]:
            start = time.time()
            info = self.MODELS_CONFIG[mk]
            pipe = self.load_model(mk, info["pipeline"])
            
            img = pipe(prompt=prompt, width=info["default_size"], height=info["default_size"],
                       generator=torch.Generator(self.device).manual_seed(seed)).images[0]
            
            img_path = f"{mk}_compare.png"
            img.save(comp_dir / img_path)
            results.append({"name": mk, "path": img_path, "time": round(time.time()-start, 1)})

        # Збірка HTML
        html = "<html><body style='background:#222;color:#fff;font-family:sans-serif;text-align:center;'><h1>Model Comparison</h1><div style='display:flex;justify-content:center;gap:20px;'>"
        for r in results:
            html += f"<div style='background:#333;padding:10px;border-radius:10px;'><h3>{r['name']}</h3><img src='{r['path']}' width='450'><p>Час: {r['time']} сек</p></div>"
        html += f"</div><p>Промпт: {prompt}</p></body></html>"
        
        with open(comp_dir / "index.html", "w", encoding="utf-8") as f: f.write(html)
        print(f"[УСПІХ] Звіт готовий: {comp_dir}/index.html")

# --- ЗАПУСК УСЬОГО ЦИКЛУ ---
if __name__ == "__main__":
    gen = ImageGenerator()
    
    # 1. Тест шаблонів
    gen.generate_from_template("sd_v1.5", "cyberpunk_portrait", {"subject": "samurai"})
    
    # 2. Тест Img2Img (якщо є input.png)
    if os.path.exists("input.png"):
        gen.generate_img2img("sd_v1.5", "input.png", "transform into a marble statue")
        
    # 3. Тест HTML-звіту (це принесе максимум балів)
    gen.compare_models("A realistic eye, macro photography, 8k")