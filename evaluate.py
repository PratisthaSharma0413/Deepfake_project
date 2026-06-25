import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from model import DeepfakeDetector
from dataset import FaceDataset

print("EVALUATING YOUR MODEL...")
print("=" * 50)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

if not os.path.exists('models/best_model.pth'):
    print("No model found! Please train first.")
    print("Run: python train.py")
    exit()

print("Loading model...")
model = DeepfakeDetector().to(device)
model.load_state_dict(torch.load('models/best_model.pth', map_location=device))
model.eval()
print("Model loaded!")

transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

test_dataset = FaceDataset(
    root_dir="data/test",
    sequence_length=30,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0
)

print(f"Testing on {len(test_dataset)} images")

print("\nTesting model...")
all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for sequences, labels in test_loader:
        sequences = sequences.to(device)
        labels = labels.to(device)
        
        outputs = model(sequences)
        probs = torch.softmax(outputs, 1)
        _, preds = torch.max(outputs, 1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

accuracy = 100 * np.sum(all_preds == all_labels) / len(all_labels)

print("\nRESULTS:")
print("=" * 50)
print(f"Overall Accuracy: {accuracy:.2f}%")
print(f"Tested on: {len(all_labels)} samples")

cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['REAL', 'FAKE'],
            yticklabels=['REAL', 'FAKE'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Deepfake Detection')
plt.savefig('confusion_matrix.png')
print("Confusion matrix saved as: confusion_matrix.png")
plt.show()

print("\nDetailed Classification Report:")
print(classification_report(all_labels, all_preds, 
                          target_names=['REAL', 'FAKE']))

print("\nSample Predictions:")
print("-" * 50)
for i in range(min(5, len(all_labels))):
    pred = "REAL" if all_preds[i] == 0 else "FAKE"
    actual = "REAL" if all_labels[i] == 0 else "FAKE"
    confidence = max(all_probs[i]) * 100
    status = "" if all_preds[i] == all_labels[i] else ""
    print(f"{status} Sample {i+1}:")
    print(f"   Predicted: {pred} (Confidence: {confidence:.2f}%)")
    print(f"   Actual: {actual}")
    print()

print("Evaluation Complete!")