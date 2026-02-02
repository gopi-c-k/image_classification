import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import timm

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------
# Define model architectures
# ------------------------------

class IndoorOutdoorModel(nn.Module):
    def __init__(self):
        super(IndoorOutdoorModel, self).__init__()
        # Use ViT (Vision Transformer) from timm with num_classes=2.
        self.model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=2)

    def forward(self, x):
        return self.model(x)


class FreshRottenModel(nn.Module):
    def __init__(self):
        super(FreshRottenModel, self).__init__()
        # Use ResNet50 from timm with num_classes=2.
        self.model = timm.create_model("resnet50", pretrained=False, num_classes=2)

    def forward(self, x):
        return self.model(x)


class FruitClassificationModel(nn.Module):
    def __init__(self):
        super(FruitClassificationModel, self).__init__()
        # Use MobileNetV3 (large) from timm with num_classes=3.
        self.model = timm.create_model("mobilenetv3_large_100", pretrained=False, num_classes=3)

    def forward(self, x):
        return self.model(x)


# ------------------------------
# Load trained models using new caching
# ------------------------------
@st.cache_resource
def load_models():
    # Indoor/Outdoor Model
    indoor_outdoor_model = IndoorOutdoorModel()
    indoor_outdoor_model.load_state_dict(torch.load("indoor_outdoor_models.pth", map_location=device), strict=False)
    indoor_outdoor_model.to(device)
    indoor_outdoor_model.eval()

    # Fresh/Rotten Model
    fresh_rotten_model = FreshRottenModel()
    fresh_rotten_model.load_state_dict(torch.load("fresh_rotten_models.pth", map_location=device), strict=False)
    fresh_rotten_model.to(device)
    fresh_rotten_model.eval()

    # Fruit Classification Model
    fruit_classification_model = FruitClassificationModel()
    fruit_classification_model.load_state_dict(torch.load("fruit_classification_models.pth", map_location=device),
                                               strict=False)
    fruit_classification_model.to(device)
    fruit_classification_model.eval()

    return indoor_outdoor_model, fresh_rotten_model, fruit_classification_model


indoor_outdoor_model, fresh_rotten_model, fruit_classification_model = load_models()

# ------------------------------
# Define image preprocessing (must match training)
# ------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ------------------------------
# Streamlit User Interface
# ------------------------------
st.title("Hybrid Image Classification")
st.write("Upload an image to predict its freshness, location, and fruit type:")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Load image using PIL
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess the image
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        # Indoor/Outdoor Prediction: 0 → INDOOR, 1 → OUTDOOR
        io_output = indoor_outdoor_model(input_tensor)
        io_pred = torch.argmax(io_output, dim=1).item()
        location = "INDOOR" if io_pred == 0 else "OUTDOOR"

        # Fresh/Rotten Prediction: 0 → FRESH, 1 → ROTTEN
        fr_output = fresh_rotten_model(input_tensor)
        fr_pred = torch.argmax(fr_output, dim=1).item()
        freshness = "FRESH" if fr_pred == 0 else "ROTTEN"

        # Fruit Classification Prediction: 0 → Apple, 1 → Banana, 2 → Orange
        fruit_output = fruit_classification_model(input_tensor)
        fruit_pred = torch.argmax(fruit_output, dim=1).item()
        fruit_labels = ["Apple", "Banana", "Orange"]
        fruit_type = fruit_labels[fruit_pred]

    # Display the results
    st.write("### Predictions:")
    st.write(f"**Location:** {location}")
    st.write(f"**Freshness:** {freshness}")
    st.write(f"**Fruit Type:** {fruit_type}")
