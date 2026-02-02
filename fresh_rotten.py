import torch
import torch.nn as nn
import torch.optim as optim
import timm
from dataset_loader import load_dataset_fresh_rotten
from sklearn.metrics import accuracy_score

class FreshRottenModel(nn.Module):
    def __init__(self):
        super(FreshRottenModel, self).__init__()
        # Using ResNet50 (pretrained) for simplicity
        self.model = timm.create_model("resnet50", pretrained=True, num_classes=2)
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
        print(f"Fresh/Rotten Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")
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
    print(f"✅ Fresh/Rotten Model Test Accuracy: {acc:.4f}")
    return model

if __name__ == "__main__":
    print("Training Fresh vs Rotten Model...")
    train_loader, test_loader = load_dataset_fresh_rotten(train_ratio=0.7)
    model = FreshRottenModel()
    model = train_model(model, train_loader, test_loader, epochs=5)
    torch.save(model.state_dict(), "fresh_rotten_model.pth")
    print("✅ Fresh/Rotten Model Saved!")
