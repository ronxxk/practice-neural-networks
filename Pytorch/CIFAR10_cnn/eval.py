from PIL import Image, UnidentifiedImageError
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
import torch
import io
from fastapi.middleware.cors import CORSMiddleware
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

from fastapi import FastAPI, File, HTTPException, UploadFile

class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.con1 = nn.Conv2d(3, 32, 5)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(2, 2)

        self.con2 = nn.Conv2d(32, 64, 5)
        self.bn2 = nn.BatchNorm2d(64)

        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.drop = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 10)

    def forward_with_activations(self, out):
        conv1 = F.relu(self.bn1(self.con1(out)))
        out = self.pool(conv1)

        conv2 = F.relu(self.bn2(self.con2(out)))
        out = self.pool(conv2)

        out = torch.flatten(out, 1)
        out = self.drop(F.relu(self.fc1(out)))
        out = F.relu(self.fc2(out))
        out = F.relu(self.fc3(out))

        output = self.fc4(out)

        return output, {"conv1": conv1, "conv2": conv2}

    def forward(self, out):
        output, _ = self.forward_with_activations(out)
        return output
    

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

net = CNN().to(device)

net.load_state_dict(
    torch.load('trained_net.pth', map_location=device, weights_only=True)
)

net.eval()

classes = (
    'plane', 'car', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
)

def load(image_file):
    image = Image.open(image_file).convert('RGB')
    image = transform(image)
    image = image.unsqueeze(0)

    return image.to(device)


def predict(image_path):

    image = [load(img) for img in image_path]

    results = []

    with torch.no_grad():

        for i in image:

            output, activations = net.forward_with_activations(i)

            probabilities = F.softmax(output, dim=1)

            confidence, predicted = torch.max(probabilities, dim=1)

            # Extract feature maps
            activation_data = {}

            for layer_name, activation in activations.items():

                feature_maps = activation.squeeze(0).cpu()

                activation_data[layer_name] = {
                    "shape": list(feature_maps.shape),
                    "filters": [
                        feature_maps[idx].tolist()
                        for idx in range(feature_maps.shape[0])
                    ]
                }

            # Prediction results
            results.append({
                "prediction": classes[predicted.item()],

                "confidence": confidence.item() * 100,

                "probabilities": {
                    classes[idx]: prob.item() * 100
                    for idx, prob in enumerate(probabilities[0])
                },

                "activations": activation_data
            })

    return results


app = FastAPI(title="CIFAR-10 Image Classifier")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


@app.post("/predict")
async def predict_image(files: list[UploadFile] = File(...)):

    samples = []

    for file in files:
        try:
            content = await file.read()
            samples.append(io.BytesIO(content))

        except Exception:
            raise HTTPException(
                status_code=400,
                detail=f"Could not read {file.filename}"
            )

    try:
        probs = predict(samples)

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    return [
        {
            "filename": file.filename,
            "data": prediction
        }
        for file, prediction in zip(files, probs)
    ]