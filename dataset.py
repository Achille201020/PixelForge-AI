import os
import shutil
import subprocess
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

def force_remove_readonly(func, path, _):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def prepare_sprites(save_dir="data/sprites", count=2000):
    os.makedirs(save_dir, exist_ok=True)
    existing = [f for f in os.listdir(save_dir) if f.endswith(".png")]
    if len(existing) >= 50:
        print(f"Dataset già presente in {save_dir} ({len(existing)} sprite)")
        return

    temp_repo = "data/temp_repo"
    if os.path.exists(temp_repo):
        shutil.rmtree(temp_repo, onexc=force_remove_readonly)


    print("Scaricamento repository sprite tramite Git...")
    repo_url = "https://github.com" + "/chrisjbillington/fugue-2x-icons.git"
    subprocess.run(["git", "clone", "--depth", "1", repo_url, temp_repo], check=True)

    # Parole chiave a tema videogioco per scartare icone da ufficio (tipo cartelle o documenti)
    game_keywords = (
        "sword", "shield", "potion", "heart", "gem", "monster", "key", 
        "crown", "fire", "star", "coin", "wand", "bow", "skull", "axe", 
        "bomb", "crystal", "diamond", "dragon", "flame", "ghost", "gold", 
        "helmet", "magic", "medal", "ring", "scroll", "snake", "spider", "trophy"
    )

    extracted = 0
    for root, _, files in os.walk(temp_repo):
        for file in files:
            if file.endswith(".png") and any(kw in file.lower() for kw in game_keywords):
                full_path = os.path.join(root, file)
                img = Image.open(full_path).convert("RGBA").resize((32, 32), Image.Resampling.NEAREST)
                if img.getextrema()[3][1] > 0:
                    # Mantiene il nome originale del file (es. potion-red.png)
                    img.save(os.path.join(save_dir, f"{extracted:04d}_{file}"))
                    extracted += 1

    shutil.rmtree(temp_repo, ignore_errors=True)
    print(f"Estratti {extracted} sprite reali 32x32 RGBA!")

class PixelSpriteDataset(Dataset):
    def __init__(self, img_dir="data/sprites"):
        self.img_dir = img_dir
        self.files = [f for f in os.listdir(img_dir) if f.endswith(".png")]
        self.transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.files[idx])
        image = Image.open(img_path).convert("RGBA")
        return self.transform(image)

if __name__ == "__main__":
    prepare_sprites(count=2000)
    dataset = PixelSpriteDataset()
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    sample_batch = next(iter(loader))
    print("Batch pronto con sprite reali:", sample_batch.shape)
