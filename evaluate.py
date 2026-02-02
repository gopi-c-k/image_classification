import torch
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from dataset_loader import load_dataset_indoor_outdoor, load_dataset_fresh_rotten, load_dataset_fruit

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load combined models from pickle file
with open("final_hybrid_model.pkl", "rb") as f:
    models = pickle.load(f)

indoor_outdoor_model = models["indoor_outdoor"]
fresh_rotten_model = models["fresh_rotten"]
fruit_classification_model = models["fruit_classification"]

indoor_outdoor_model.to(device)
fresh_rotten_model.to(device)
fruit_classification_model.to(device)

def evaluate_model(model, test_loader, task_name, class_names):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")
    print(f"\n{task_name} Metrics:")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"{task_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

# Evaluate Indoor vs Outdoor
_, test_loader_io = load_dataset_indoor_outdoor(train_ratio=0.7)
evaluate_model(indoor_outdoor_model, test_loader_io, "Indoor vs Outdoor", ["INDOOR", "OUTDOOR"])

# Evaluate Fresh vs Rotten
_, test_loader_fr = load_dataset_fresh_rotten(train_ratio=0.7)
evaluate_model(fresh_rotten_model, test_loader_fr, "Fresh vs Rotten", ["FRESH", "ROTTEN"])

# Evaluate Fruit Classification
_, test_loader_fruit = load_dataset_fruit(train_ratio=0.8)
evaluate_model(fruit_classification_model, test_loader_fruit, "Fruit Classification", ["Apple", "Banana", "Orange"])
