import os
import glob
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import random

# Define a custom dataset that loads images from given paths and labels.
class CustomImageDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        label = self.labels[idx]
        return image, label

# Transformation to be applied on all images.
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    # Normalization values are standard for timm models.
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# The root dataset folder (update this path if needed)
dataset_path = "dip_data_final"

def load_dataset_indoor_outdoor(train_ratio=0.7):
    """Loads dataset for Indoor vs Outdoor.
       Assumes structure:
         dip_data_final/INDOOR/... and dip_data_final/OUTDOOR/...
    """
    image_paths = []
    labels = []
    # Use uppercase keys since folder names are uppercase.
    for cls in ["INDOOR", "OUTDOOR"]:
        dir_path = os.path.join(dataset_path, cls)
        paths = glob.glob(os.path.join(dir_path, "**", "*.*"), recursive=True)
        image_paths.extend(paths)
        label = 0 if cls == "INDOOR" else 1
        labels.extend([label] * len(paths))
    # Shuffle dataset
    combined = list(zip(image_paths, labels))
    random.shuffle(combined)
    image_paths, labels = zip(*combined)
    split_idx = int(train_ratio * len(image_paths))
    train_ds = CustomImageDataset(image_paths[:split_idx], labels[:split_idx], transform)
    test_ds = CustomImageDataset(image_paths[split_idx:], labels[split_idx:], transform)
    return DataLoader(train_ds, batch_size=32, shuffle=True), DataLoader(test_ds, batch_size=32, shuffle=False)

def load_dataset_fresh_rotten(train_ratio=0.7):
    """Loads dataset for Fresh vs Rotten.
       Assumes structure:
         dip_data_final/INDOOR/FRESH/...
         dip_data_final/INDOOR/ROTTEN/...
         dip_data_final/OUTDOOR/FRESH/...
         dip_data_final/OUTDOEN/ROTTEN/...
       Label: FRESH -> 0, ROTTEN -> 1
    """
    image_paths = []
    labels = []
    for parent in ["INDOOR", "OUTDOOR"]:
        for cls in ["FRESH", "ROTTEN"]:
            dir_path = os.path.join(dataset_path, parent, cls)
            paths = glob.glob(os.path.join(dir_path, "**", "*.*"), recursive=True)
            image_paths.extend(paths)
            label = 0 if cls == "FRESH" else 1
            labels.extend([label] * len(paths))
    combined = list(zip(image_paths, labels))
    random.shuffle(combined)
    image_paths, labels = zip(*combined)
    split_idx = int(train_ratio * len(image_paths))
    train_ds = CustomImageDataset(image_paths[:split_idx], labels[:split_idx], transform)
    test_ds = CustomImageDataset(image_paths[split_idx:], labels[split_idx:], transform)
    return DataLoader(train_ds, batch_size=32, shuffle=True), DataLoader(test_ds, batch_size=32, shuffle=False)

def load_dataset_fruit(train_ratio=0.8):
    """Loads dataset for Fruit Classification.
       Assumes structure:
         dip_data_final/INDOOR/FRESH/Apple, Banana, Orange, and similarly under ROTTEN and in OUTDOOR.
       Labels: Apple -> 0, Banana -> 1, Orange -> 2.
    """
    image_paths = []
    labels = []
    fruit_classes = {"Apple": 0, "Banana": 1, "Orange": 2}
    for parent in ["INDOOR", "OUTDOOR"]:
        for freshness in ["FRESH", "ROTTEN"]:
            for fruit, label in fruit_classes.items():
                dir_path = os.path.join(dataset_path, parent, freshness, fruit)
                paths = glob.glob(os.path.join(dir_path, "**", "*.*"), recursive=True)
                image_paths.extend(paths)
                labels.extend([label] * len(paths))
    combined = list(zip(image_paths, labels))
    random.shuffle(combined)
    image_paths, labels = zip(*combined)
    split_idx = int(train_ratio * len(image_paths))
    train_ds = CustomImageDataset(image_paths[:split_idx], labels[:split_idx], transform)
    test_ds = CustomImageDataset(image_paths[split_idx:], labels[split_idx:], transform)
    return DataLoader(train_ds, batch_size=32, shuffle=True), DataLoader(test_ds, batch_size=32, shuffle=False)

if __name__ == "__main__":
    # For testing the loaders:
    dl_io, _ = load_dataset_indoor_outdoor()
    dl_fr, _ = load_dataset_fresh_rotten()
    dl_fruit, _ = load_dataset_fruit()
    print("✅ Dataset loaders are working!")
