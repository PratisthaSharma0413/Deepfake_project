import torch
from torchvision import transforms
from dataset import FaceDataset

print("Testing dataset loader...")
print("=" * 40)

transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

try:
    train_dataset = FaceDataset(
        root_dir="data/train",
        sequence_length=30,
        transform=transform
    )
    
    print(f"\nTraining dataset loaded!")
    print(f"Total sequences: {len(train_dataset)}")
    
    if len(train_dataset) > 0:
        sample, label = train_dataset[0]
        print(f"Sample shape: {sample.shape}")
        label_name = "REAL" if label == 0 else "FAKE"
        print(f"Label: {label_name}")
        print(f"Dataset is working correctly!")
    
except Exception as e:
    print(f"\nERROR loading dataset: {e}")
    print("Please check your folder structure.")