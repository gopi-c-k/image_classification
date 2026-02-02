import os
import glob
import random
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import math

# -------------------------------
# Configuration
# -------------------------------
dataset_path = "dip_data_final"

# Dataset folder structure as provided:
structure = {
    "INDOOR": {
        "FRESH": ["Apple", "Banana", "Orange"],
        "ROTTEN": ["Apple", "Banana", "Orange"]
    },
    "OUTDOOR": {
        "FRESH": ["Apple", "Banana", "Orange"],
        "ROTTEN": ["Apple", "Banana", "Orange"]
    }
}

# -------------------------------
# 1. Counting Images
# -------------------------------
def count_images(dataset_path, structure):
    counts = {}
    for location, freshness_dict in structure.items():
        counts[location] = {}
        for freshness, fruits in freshness_dict.items():
            counts[location][freshness] = {}
            for fruit in fruits:
                folder = os.path.join(dataset_path, location, freshness, fruit)
                images = glob.glob(os.path.join(folder, "*.*"))
                counts[location][freshness][fruit] = len(images)
    return counts

counts = count_images(dataset_path, structure)
print("Image Counts per Category:")
for loc in counts:
    for fresh in counts[loc]:
        for fruit in counts[loc][fresh]:
            print(f"{loc} / {fresh} / {fruit}: {counts[loc][fresh][fruit]} images")

# -------------------------------
# 2. Computing Additional Metrics
# -------------------------------
def compute_metrics(dataset_path, structure):
    metrics = {}
    for location, freshness_dict in structure.items():
        metrics[location] = {}
        for freshness, fruits in freshness_dict.items():
            metrics[location][freshness] = {}
            for fruit in fruits:
                folder = os.path.join(dataset_path, location, freshness, fruit)
                images = glob.glob(os.path.join(folder, "*.*"))
                count = len(images)
                total_width = 0
                total_height = 0
                total_size = 0
                for img_path in images:
                    try:
                        with Image.open(img_path) as img:
                            width, height = img.size
                            total_width += width
                            total_height += height
                        total_size += os.path.getsize(img_path)
                    except Exception as e:
                        print("Error processing image", img_path, e)
                avg_width = total_width / count if count > 0 else 0
                avg_height = total_height / count if count > 0 else 0
                avg_size = (total_size / count) / 1024 if count > 0 else 0  # in KB
                metrics[location][freshness][fruit] = {
                    "count": count,
                    "avg_width": avg_width,
                    "avg_height": avg_height,
                    "avg_size_kb": avg_size
                }
    return metrics

metrics = compute_metrics(dataset_path, structure)
print("\nAdditional Metrics per Category:")
for loc in metrics:
    for fresh in metrics[loc]:
        for fruit in metrics[loc][fresh]:
            met = metrics[loc][fresh][fruit]
            print(f"{loc} / {fresh} / {fruit}: Count = {met['count']}, "
                  f"Avg Width = {met['avg_width']:.1f}px, "
                  f"Avg Height = {met['avg_height']:.1f}px, "
                  f"Avg Size = {met['avg_size_kb']:.1f} KB")

# -------------------------------
# 3. Visualizing Class Distributions with Pie Charts
# -------------------------------
# Aggregate counts for each classification level
location_counts = {}
freshness_counts = {"FRESH": 0, "ROTTEN": 0}
fruit_counts = {"Apple": 0, "Banana": 0, "Orange": 0}

for loc in counts:
    total_loc = 0
    for fresh in counts[loc]:
        for fruit in counts[loc][fresh]:
            cnt = counts[loc][fresh][fruit]
            total_loc += cnt
            freshness_counts[fresh] += cnt
            fruit_counts[fruit] += cnt
    location_counts[loc] = total_loc

# Plot Pie Charts
plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.pie(location_counts.values(), labels=location_counts.keys(), autopct='%1.1f%%', startangle=90)
plt.title("Location Distribution")

plt.subplot(1,3,2)
plt.pie(freshness_counts.values(), labels=freshness_counts.keys(), autopct='%1.1f%%', startangle=90)
plt.title("Freshness Distribution")

plt.subplot(1,3,3)
plt.pie(fruit_counts.values(), labels=fruit_counts.keys(), autopct='%1.1f%%', startangle=90)
plt.title("Fruit Distribution")

plt.tight_layout()
plt.show()

# -------------------------------
# 4. Visualizing Average Metrics for Each Fruit
# -------------------------------
# Collect metrics for each fruit across all locations and freshness levels
fruit_metric = {"Apple": {"avg_width": [], "avg_height": [], "avg_size_kb": []},
                "Banana": {"avg_width": [], "avg_height": [], "avg_size_kb": []},
                "Orange": {"avg_width": [], "avg_height": [], "avg_size_kb": []}}

for loc in metrics:
    for fresh in metrics[loc]:
        for fruit in metrics[loc][fresh]:
            fruit_metric[fruit]["avg_width"].append(metrics[loc][fresh][fruit]["avg_width"])
            fruit_metric[fruit]["avg_height"].append(metrics[loc][fresh][fruit]["avg_height"])
            fruit_metric[fruit]["avg_size_kb"].append(metrics[loc][fresh][fruit]["avg_size_kb"])

# Compute average of these metrics per fruit category
fruit_avg = {}
for fruit in fruit_metric:
    fruit_avg[fruit] = {
        "avg_width": np.mean(fruit_metric[fruit]["avg_width"]),
        "avg_height": np.mean(fruit_metric[fruit]["avg_height"]),
        "avg_size_kb": np.mean(fruit_metric[fruit]["avg_size_kb"])
    }

fruits = list(fruit_avg.keys())
widths = [fruit_avg[f]["avg_width"] for f in fruits]
heights = [fruit_avg[f]["avg_height"] for f in fruits]
sizes = [fruit_avg[f]["avg_size_kb"] for f in fruits]

plt.figure(figsize=(15,4))

plt.subplot(1,3,1)
plt.bar(fruits, widths, color='skyblue')
plt.title("Avg Width (px)")
plt.ylabel("Pixels")

plt.subplot(1,3,2)
plt.bar(fruits, heights, color='lightgreen')
plt.title("Avg Height (px)")
plt.ylabel("Pixels")

plt.subplot(1,3,3)
plt.bar(fruits, sizes, color='salmon')
plt.title("Avg File Size (KB)")
plt.ylabel("Kilobytes")

plt.tight_layout()
plt.show()

# -------------------------------
# 5. Display Sample Images from Each Category
# -------------------------------
def show_samples(dataset_path, structure, samples_per_class=3):
    # Total groups = number of subcategories
    groups = sum(len(fruits) for freshness in structure.values() for fruits in freshness.values())
    total_images = groups * samples_per_class

    # Define grid dimensions (choose a fixed number of columns, e.g., 6)
    n_cols = 6
    n_rows = math.ceil(total_images / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 2))
    axes = axes.flatten()  # Flatten for iteration
    idx = 0
    for location, freshness_dict in structure.items():
        for freshness, fruits in freshness_dict.items():
            for fruit in fruits:
                folder = os.path.join(dataset_path, location, freshness, fruit)
                images = glob.glob(os.path.join(folder, "*.*"))
                if images:
                    sample_paths = random.sample(images, min(samples_per_class, len(images)))
                    for img_path in sample_paths:
                        if idx < len(axes):
                            img = Image.open(img_path).convert("RGB")
                            axes[idx].imshow(img)
                            axes[idx].axis("off")
                            axes[idx].set_title(f"{location}\n{freshness}\n{fruit}", fontsize=8)
                            idx += 1
    # Turn off any unused axes
    for i in range(idx, len(axes)):
        axes[i].axis("off")
    plt.tight_layout()
    plt.show()

show_samples(dataset_path, structure, samples_per_class=3)

# -------------------------------
# 6. Plot Histogram for a Sample Image
# -------------------------------
def plot_histogram(image_path):
    img = Image.open(image_path).convert("RGB")
    img_array = np.array(img)
    plt.figure(figsize=(10, 4))
    for i, color in enumerate(['Red', 'Green', 'Blue']):
        plt.subplot(1, 3, i+1)
        plt.hist(img_array[:,:,i].ravel(), bins=256, color=color.lower(), alpha=0.7)
        plt.title(f"{color} Histogram")
    plt.tight_layout()
    plt.show()

sample_folder = os.path.join(dataset_path, "INDOOR", "FRESH", "Apple")
sample_images = glob.glob(os.path.join(sample_folder, "*.*"))
if sample_images:
    sample_image = random.choice(sample_images)
    plot_histogram(sample_image)
