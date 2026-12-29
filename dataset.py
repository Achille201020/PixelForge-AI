import os
import stat
import shutil
import subprocess
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

# Codici Unicode esadecimali di Twemoji divisi per espressione
EMOJI_CATEGORIES = {
    0: { # Felici, sorrisi, amore
        "1f600", "1f601", "1f602", "1f603", "1f604", "1f605", "1f606", "1f607",
        "1f609", "1f60a", "1f60b", "1f60c", "1f60d", "1f618", "1f617", "1f619",
        "1f61a", "1f642", "1f643", "1f917", "1f923", "1f929", "1f970", "1f973", "263a"
    },
    1: { # Tristi, arrabbiate, paura, pianto
        "1f612", "1f613", "1f614", "1f616", "1f61e", "1f61f", "1f620", "1f621",
        "1f622", "1f623", "1f624", "1f625", "1f628", "1f629", "1f62a", "1f62b",
        "1f62d", "1f630", "1f631", "1f63f", "1f640", "1f92c", "1f97a", "2639"
    },
    2: { # Sorprese, cool, strane, occhiali, linguaccia
        "1f60e", "1f60f", "1f610", "1f611", "1f615", "1f61b", "1f61c", "1f61d",
        "1f626", "1f627", "1f62e", "1f62f", "1f632", "1f633", "1f634", "1f635",
        "1f636", "1f637", "1f644", "1f910", "1f911", "1f912", "1f913", "1f914",
        "1f915", "1f920", "1f922", "1f924", "1f925", "1f928", "1f92a", "1f92b",
        "1f92d", "1f92e", "1f92f", "1f9d0"
    },
    3: { # Speciali: gatti, scimmie, robot, alieni, teschi, fantasmi, diavoletti
        "1f608", "1f47f", "1f480", "2620", "1f47b", "1f47d", "1f47e", "1f916",
        "1f383", "1f63a", "1f638", "1f639", "1f63b", "1f63c", "1f63d", "1f63e",
        "1f648", "1f649", "1f64a", "1f921", "1f4a9"
    }
}

def force_remove_readonly(func, path, _):
    os.chmod(path, stat.S_IWRITE)
    func(path)

def get_emoji_category(code):
    for cat_id, codes in EMOJI_CATEGORIES.items():
        if code in codes:
            return cat_id
    return None

def prepare_emoji_dataset(save_dir="data/sprites"):
    os.makedirs(save_dir, exist_ok=True)
    existing = [f for f in os.listdir(save_dir) if f.endswith(".png")]
    if len(existing) >= 80:
        print(f"Dataset emoji già pronto in {save_dir} ({len(existing)} file)")
        return

    temp_repo = "data/temp_twemoji"
    if os.path.exists(temp_repo):
        shutil.rmtree(temp_repo, onexc=force_remove_readonly)

    print("Scaricamento emoji ufficiali Twemoji da GitHub...")
    repo_url = "https://github.com" + "/twitter/twemoji.git"
    subprocess.run(["git", "clone", "--depth", "1", repo_url, temp_repo], check=True)

    source_folder = os.path.join(temp_repo, "assets", "72x72")
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    total = 0

    for file in os.listdir(source_folder):
        if not file.endswith(".png"):
            continue
        code = file.replace(".png", "").lower()
        cat = get_emoji_category(code)
        if cat is None:
            continue

        img_path = os.path.join(source_folder, file)
        img = Image.open(img_path).convert("RGBA")
        # Ridimensiona a 32x32 mantenendo i bordi netti per stile pixel art
        img = img.resize((32, 32), Image.Resampling.NEAREST)
        img.save(os.path.join(save_dir, f"cat{cat}_{code}.png"))
        counts[cat] += 1
        total += 1

    shutil.rmtree(temp_repo, onexc=force_remove_readonly)
    print(f"Estratte {total} faccine emoji 32x32! Distribuzione: {counts}")

class EmojiDataset(Dataset):
    def __init__(self, img_dir="data/sprites"):
        self.img_dir = img_dir
        self.files = [f for f in os.listdir(img_dir) if f.endswith(".png")]
        # Data augmentation mirata sulle faccine (rotazioni leggere, shift e cambio tonalità sottile)
        self.transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filename = self.files[idx]
        img_path = os.path.join(self.img_dir, filename)
        image = Image.open(img_path).convert("RGBA")
        label = int(filename[3])
        return self.transform(image), torch.tensor(label, dtype=torch.long)

if __name__ == "__main__":
    prepare_emoji_dataset()
    ds = EmojiDataset()
    print(f"Dataset pronto con {len(ds)} emoji 32x32 RGBA!")
