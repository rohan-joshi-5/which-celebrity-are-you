import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split

def train_model():
    # 1. Device configuration (GPU, MPS for Apple Silicon, or CPU)
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print("Using device:", device)

    # 2. Enhanced Data Transformations to aggressively fight overfitting
    transform = transforms.Compose([
        transforms.Resize((240, 240)),
        transforms.RandomCrop((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 3. Load Dataset
    data_dir = './data'
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Missing directory: '{data_dir}'. Please ensure it contains your actor folders.")

    full_dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    class_names = full_dataset.classes
    num_classes = len(class_names)
    print(f"Detected {num_classes} classes/actors.")

    # Save class names to JSON
    with open('class_names.json', 'w') as f:
        json.dump(class_names, f)
    print("Saved 'class_names.json'.")

    # Split into Train (80%) and Validation (20%)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # INCREASED BATCH SIZE: 16GB memory can easily handle batch_size=64 for ResNet18
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=2)

    # 4. Initialize ResNet-18
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    
    # Freeze all layers by default
    for param in model.parameters():
        param.requires_grad = False

    # UNFREEZE DEEPER LAYERS: Let layer3 and layer4 adapt to facial features
    for param in model.layer3.parameters():
        param.requires_grad = True
    for param in model.layer4.parameters():
        param.requires_grad = True

    # 5. Construct a more robust classification head with Dropout
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.Dropout(0.5),  # Randomly zeroes out 50% of the nodes during training batches
        nn.Linear(512, num_classes)
    )
    model = model.to(device)

    # 6. Setup Differential Learning Rates
    criterion = nn.CrossEntropyLoss()
    
    # Deep features adapt slowly; custom head adapts quickly
    optimizer = optim.Adam([
        {'params': model.layer3.parameters(), 'lr': 1e-5},
        {'params': model.layer4.parameters(), 'lr': 1e-5},
        {'params': model.fc.parameters(), 'lr': 1e-3}
    ])

    # ADDED SCHEDULER: Drops learning rate if validation accuracy plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    # 7. Training Loop
    epochs = 80  # Increased epochs to give the deeper layers time to learn
    print("Starting optimized training...")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        
        # Validation Phase
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_acc = (correct / total) * 100 if total > 0 else 0
        print(f"Epoch {epoch+1}/{epochs} -> Loss: {epoch_loss:.4f} | Val Accuracy: {val_acc:.2f}%")
        
        # Step the scheduler based on validation accuracy
        scheduler.step(val_acc)

    # 8. Save trained weights
    torch.save(model.state_dict(), 'celebrity_weights.pth')
    print("Training complete. Model weights saved as 'celebrity_weights.pth'.")

if __name__ == '__main__':
    train_model()