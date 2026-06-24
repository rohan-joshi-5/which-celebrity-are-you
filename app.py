import json
import os
import torch
import torch.nn as nn
from torchvision import transforms, models
import gradio as gr

# 1. Setup Architecture and Load Dependencies
if not os.path.exists('class_names.json') or not os.path.exists('celebrity_weights.pth'):
    raise FileNotFoundError("Missing 'class_names.json' or 'celebrity_weights.pth'. Run train.py first.")

with open('class_names.json', 'r') as f:
    class_names = json.load(f)
num_classes = len(class_names)

# 2. Rebuild model
device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Loading inference model on: {device}")

model = models.resnet18()
num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(num_features, 512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, num_classes)
)
model.load_state_dict(torch.load('celebrity_weights.pth', map_location=device))
model = model.to(device)
model.eval()

# 3. Prediction function
CONFIDENCE_THRESHOLD = 40.0  # Below this, we say "no confident match"

def predict_celebrity(image):
    if image is None:
        return "Please upload an image."

    # FIX: Match training preprocessing exactly
    # Training: Resize(240) -> RandomCrop(224)
    # Inference: Resize(240) -> CenterCrop(224)  <-- deterministic equivalent
    transform = transforms.Compose([
        transforms.Resize((240, 240)),       # same as training
        transforms.CenterCrop((224, 224)),   # deterministic version of RandomCrop
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)

    # Get top 3 predictions
    top3_probs, top3_idxs = torch.topk(probabilities, 3)

    top_confidence = top3_probs[0].item() * 100

    # Low confidence check
    if top_confidence < CONFIDENCE_THRESHOLD:
        result = f"⚠️ No confident match found (best was {top_confidence:.1f}%).\nTry a clearer, front-facing photo.\n\n"
    else:
        result = ""

    result += "🎬 Top Matches:\n"
    for i in range(3):
        name = class_names[top3_idxs[i].item()].replace("_", " ").title()
        prob = top3_probs[i].item() * 100
        bar = "█" * int(prob / 5)  # simple visual bar
        result += f"{i+1}. {name} — {prob:.1f}% {bar}\n"

    return result

# 4. Gradio Interface
interface = gr.Interface(
    fn=predict_celebrity,
    inputs=gr.Image(type="pil", label="Upload your face image"),
    outputs=gr.Textbox(label="Celebrity Match Results"),
    title="Celebrity Lookalike Finder",
    description=f"Upload a photo to see which of the {num_classes} actors matches your face closest."
)

if __name__ == '__main__':
    interface.launch()