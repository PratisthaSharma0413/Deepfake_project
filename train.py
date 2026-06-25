import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import os

from model import DeepfakeDetector
from dataset import FaceDataset

print("STARTING TRAINING...")
print("=" * 50)

EPOCHS = 10
BATCH_SIZE = 4
SEQUENCE_LENGTH = 30
LEARNING_RATE = 0.0001

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if device.type == 'cpu':
    print("Using CPU - training will be slow!")
    print("Consider using Google Colab for faster training.")

print("\nLoading data...")

transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

if not os.path.exists("data/train/real_faces"):
    print("\nERROR: Data not found!")
    print("Please run preprocess.py first.")
    exit()

train_dataset = FaceDataset(
    root_dir="data/train",
    sequence_length=SEQUENCE_LENGTH,
    transform=transform
)

test_dataset = FaceDataset(
    root_dir="data/test",
    sequence_length=SEQUENCE_LENGTH,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print(f"Training batches: {len(train_loader)}")
print(f"Testing batches: {len(test_loader)}")

print("\nCreating model...")
model = DeepfakeDetector().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

print("\nStarting training...")
best_accuracy = 0.0

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print("-" * 40)
    
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    progress_bar = tqdm(train_loader, desc="Training")
    for sequences, labels in progress_bar:
        sequences = sequences.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(sequences)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()
        
        progress_bar.set_postfix({
            'Loss': f"{loss.item():.4f}",
            'Acc': f"{100 * train_correct / train_total:.2f}%"
        })
    
    train_accuracy = 100 * train_correct / train_total
    avg_train_loss = train_loss / len(train_loader)
    
    model.eval()
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for sequences, labels in test_loader:
            sequences = sequences.to(device)
            labels = labels.to(device)
            
            outputs = model(sequences)
            _, predicted = torch.max(outputs, 1)
            
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()
    
    test_accuracy = 100 * test_correct / test_total
    
    print(f"\nResults:")
    print(f"   Train Loss: {avg_train_loss:.4f}")
    print(f"   Train Accuracy: {train_accuracy:.2f}%")
    print(f"   Test Accuracy: {test_accuracy:.2f}%")
    
    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        os.makedirs("models", exist_ok=True)
        torch.save(model.state_dict(), 'models/best_model.pth')
        print(f"Best model saved! (Accuracy: {best_accuracy:.2f}%)")
    
    print("-" * 40)

print(f"\nTRAINING COMPLETE!")
print(f"Best Test Accuracy: {best_accuracy:.2f}%")
print("\nYour model is saved in: models/best_model.pth")