import os
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

CATEGORIES = {
    0: ("potion", "bomb", "heart", "coin", "crystal", "gem", "diamond", "star", "medal"),
    1: ("sword", "axe", "wand", "bow", "flame", "fire"),
    2: ("shield", "helmet", "crown", "ring", "key", "scroll", "trophy"),
    3: ("monster", "ghost", "dragon", "skull", "snake", "spider")
}

def get_label_from_filename(filename):
    name = filename.lower()
    for label_id, keywords in CATEGORIES.items():
        if any(kw in name for kw in keywords):
            return label_id
    return 0

class ConditionalSpriteDataset(Dataset):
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
        label = get_label_from_filename(filename)
        return self.transform(image), torch.tensor(label, dtype=torch.long)
