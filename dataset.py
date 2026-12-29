import os
import stat
import shutil
import subprocess
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

CATEGORIES = {
    0: ("potion", "bomb", "heart", "coin", "crystal", "gem", "diamond", "star", "medal", "berry", "ball", "stone", "orb", "bottle"),
    1: ("sword", "axe", "wand", "bow", "flame", "fire", "dagger", "spear", "staff", "hammer", "blade", "arrow"),
    2: ("shield", "helmet", "crown", "ring", "key", "scroll", "trophy", "armor", "boots", "glove", "hat", "amulet"),
    3: ("monster", "ghost", "dragon", "skull", "snake", "spider", "pokemon", "slime", "goblin", "bat", "skeleton", "beast")
}

def force_remove_readonly(func, path, _):
    os.chmod(path, stat.S_IWRITE)
    func(path)

def get_label_from_filename(filename):
    name = filename.lower()
    for label_id, keywords in CATEGORIES.items():
        if any(kw in name for kw in keywords):
            return label_id
    return 0

def prepare_large_dataset(save_dir="data/sprites", max_per_category=1500):
    os.makedirs(save_dir, exist_ok=True)
    existing = [f for f in os.listdir(save_dir) if f.endswith(".png")]
    if len(existing) >= 1000:
        print(f"Dataset già pronto in {save_dir} ({len(existing)} sprite)")
        return

    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    total_saved = 0

    # Repository GitHub pubblici con sprite pixel art trasparenti
    sources = [
        ("https://github.com" + "/chrisjbillington/fugue-2x-icons.git", "fugue", None),
        ("https://github.com" + "/PokeAPI/sprites.git", "pokeapi", 3), # Sprites Pokémon -> categoria Creature/Mostri
    ]

    for repo_url, prefix, forced_cat in sources:
        temp_repo = f"data/temp_{prefix}"
        if os.path.exists(temp_repo):
            shutil.rmtree(temp_repo, onexc=force_remove_readonly)

        print(f"Scaricamento dataset '{prefix}' da GitHub...")
        subprocess.run(["git", "clone", "--depth", "1", repo_url, temp_repo], check=True)

        for root, _, files in os.walk(temp_repo):
            # Per PokeAPI ignoriamo le cartelle back/shiny duplicate per tenere varietà pulita
            if prefix == "pokeapi" and ("back" in root or "other" in root):
                continue

            for file in files:
                if not file.endswith(".png"):
                    continue

                if forced_cat is not None:
                    cat = forced_cat
                else:
                    # Scarta icone non a tema game/RPG dal pack generale
                    all_kws = sum(CATEGORIES.values(), ())
                    if not any(kw in file.lower() for kw in all_kws):
                        continue
                    cat = get_label_from_filename(file)

                if counts[cat] >= max_per_category:
                    continue

                full_path = os.path.join(root, file)
                try:
                    img = Image.open(full_path).convert("RGBA")
                    # Ritaglia eventuali bordi vuoti prima di ridimensionare a 32x32
                    bbox = img.getbbox()
                    if bbox:
                        img = img.crop(bbox)
                    img = img.resize((32, 32), Image.Resampling.NEAREST)

                    if img.getextrema()[3][1] > 0:
                        out_name = f"cat{cat}_{total_saved:05d}_{file}"
                        img.save(os.path.join(save_dir, out_name))
                        counts[cat] += 1
                        total_saved += 1
                except Exception:
                    continue

        shutil.rmtree(temp_repo, onexc=force_remove_readonly)

    print(f"Completato! Salvati {total_saved} sprite totali. Distribuzione per categoria: {counts}")

class ConditionalSpriteDataset(Dataset):
    def __init__(self, img_dir="data/sprites"):
        self.img_dir = img_dir
        self.files = [f for f in os.listdir(img_dir) if f.endswith(".png")]
        self.transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=0, translate=(0.06, 0.06)), # Leggera traslazione per aumentare la varietà
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filename = self.files[idx]
        img_path = os.path.join(self.img_dir, filename)
        image = Image.open(img_path).convert("RGBA")
        
        if filename.startswith("cat") and filename[3].isdigit():
            label = int(filename[3])
        else:
            label = get_label_from_filename(filename)
            
        return self.transform(image), torch.tensor(label, dtype=torch.long)

if __name__ == "__main__":
    prepare_large_dataset()
    ds = ConditionalSpriteDataset()
    print(f"Dataset pronto con {len(ds)} sprite 32x32 RGBA!")
