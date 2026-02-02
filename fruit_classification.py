import torch
import torch.nn as nn
import torch.optim as optim
import timm
from dataset_loader import load_dataset_fruit
from sklearn.metrics import accuracy_score

class FruitClassificationModel(nn.Module):
    def __init__(self):
        super(FruitClassificationModel, self).__init__()
        # Use MobileNetV3 for fruit classification (3 classes)
        self.model = timm.create_model("mobilenetv3_large_100", pretrained=True, num_classes=3)
    def forward(self, x):
        return self.model(x)

def train_model(model, train_loader, test_loader, epochs=5, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        all_preds, all_labels = [], []
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Fruit Classification Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")
    # Evaluate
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
    print(f"✅ Fruit Classification Model Test Accuracy: {acc:.4f}")
    return model

if __name__ == "__main__":
    print("Training Fruit Classification Model...")
    train_loader, test_loader = load_dataset_fruit(train_ratio=0.8)
    model = FruitClassificationModel()
    model = train_model(model, train_loader, test_loader, epochs=5)
    torch.save(model.state_dict(), "fruit_classification_model.pth")
    print("✅ Fruit Classification Model Saved!")
