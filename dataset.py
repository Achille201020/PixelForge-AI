import os
import stat
import shutil
import subprocess
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

EMOJI_CATEGORIES = {
    0: { # Felici, sorrisi, amore
        "1f600", "1f601", "1f602", "1f603", "1f604", "1f605", "1f606", "1f607",
        "1f609", "1f60a", "1f60b", "1f60c", "1f60d", "1f618", "1f617", "1f619",
        "1f61a", "1f642", "1f917", "1f923", "1f929", "1f970", "1f973", "263a"
    },
    1: { # Tristi, arrabbiate, paura, pianto
        "1f612", "1f613", "1f614", "1f616", "1f61e", "1f61f", "1f620", "1f621",
        "1f622", "1f623", "1f624", "1f625", "1f628", "1f629", "1f62a", "1f62b",
        "1f62d", "1f630", "1f631", "1f97a", "2639"
    },
    2: { # Sorprese, cool, strane, occhiali, linguaccia
        "1f60e", "1f60f", "1f610", "1f611", "1f615", "1f61b", "1f61c", "1f61d",
        "1f626", "1f627", "1f62e", "1f62f", "1f632", "1f633", "1f634", "1f635",
        "1f636", "1f644", "1f910", "1f911", "1f913", "1f914", "1f920", "1f924",
        "1f925", "1f928", "1f92a", "1f92b", "1f92d", "1f92f", "1f9d0"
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
    if len(existing) >= 180:
        print(f"Dataset multi-sorgente 64x64 già pronto in {save_dir} ({len(existing)} file)")
        return

    # Pulisce eventuali vecchi file parziali
    for f in existing:
        os.remove(os.path.join(save_dir, f))

    sources = [
        ("https://github.com" + "/twitter/twemoji.git", os.path.join("assets", "72x72"), "twemoji"),
        ("https://github.com" + "/hfg-gmuend/openmoji.git", os.path.join("color", "72x72"), "openmoji"),
        ("https://github.com" + "/googlefonts/noto-emoji.git", os.path.join("png", "72"), "noto")
    ]

    counts = {0: 0, 1: 0, 2: 0}
    total = 0

    for repo_url, rel_path, prefix in sources:
        temp_repo = f"data/temp_{prefix}"
        if os.path.exists(temp_repo):
            shutil.rmtree(temp_repo, onexc=force_remove_readonly)

        print(f"Scaricamento set '{prefix}' da GitHub...")
        subprocess.run(["git", "clone", "--depth", "1", repo_url, temp_repo], check=True)

        source_folder = os.path.join(temp_repo, rel_path)
        if not os.path.exists(source_folder):
            shutil.rmtree(temp_repo, onexc=force_remove_readonly)
            continue

        for file in os.listdir(source_folder):
            if not file.endswith(".png"):
                continue
            # Normalizza il nome file (es. emoji_u1f600.png o 1F600.png -> 1f600)
            code = file.replace(".png", "").replace("emoji_u", "").lower()
            cat = get_emoji_category(code)
            if cat is None:
                continue

            img_path = os.path.join(source_folder, file)
            try:
                img = Image.open(img_path).convert("RGBA")
                img = img.resize((64, 64), Image.Resampling.NEAREST)
                img.save(os.path.join(save_dir, f"cat{cat}_{prefix}_{code}.png"))
                counts[cat] += 1
                total += 1
            except Exception:
                continue

        shutil.rmtree(temp_repo, onexc=force_remove_readonly)

    print(f"Completato! Estratte {total} faccine emoji 64x64! Distribuzione: {counts}")

class EmojiDataset(Dataset):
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
        filename = self.files[idx]
        img_path = os.path.join(self.img_dir, filename)
        image = Image.open(img_path).convert("RGBA")
        label = int(filename[3])
        return self.transform(image), torch.tensor(label, dtype=torch.long)

if __name__ == "__main__":
    prepare_emoji_dataset()
    ds = EmojiDataset()
    print(f"Dataset pronto con {len(ds)} emoji 64x64 RGBA!")
