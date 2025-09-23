
from fastapi import FastAPI
from pydantic import BaseModel
import torch, torch.nn as nn
import base64, io
from PIL import Image
import numpy as np

class SmallCNN(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32*7*7, 128), nn.ReLU(),
            nn.Linear(128, n_classes)
        )
    def forward(self, x): return self.net(x)

app = FastAPI(title="MNIST Inference")

model = SmallCNN()
model.load_state_dict(torch.load("model.pt", map_location="cpu"))
model.eval()

class PredictRequest(BaseModel):
    image_b64: str  # grayscale 28x28 PNG base64

@app.post("/predict")
def predict(req: PredictRequest):
    img_bytes = base64.b64decode(req.image_b64)
    im = Image.open(io.BytesIO(img_bytes)).convert("L").resize((28,28))
    arr = np.array(im, dtype=np.float32)/255.0
    arr = (arr - 0.1307)/0.3081
    x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # [1,1,28,28]
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).numpy().tolist()[0]
        pred = int(np.argmax(probs))
    return {"pred": pred, "probs": probs}
