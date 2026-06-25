import torch
from torch.utils.data import Dataset
from PIL import Image
import os
import random

class FaceDataset(Dataset):
    
    def __init__(self, root_dir, sequence_length=30, transform=None):
        self.root_dir = root_dir
        self.sequence_length = sequence_length
        self.transform = transform
        self.samples = []
        
        for label, class_name in enumerate(['real_faces', 'fake_faces']):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.exists(class_dir):
                images = [f for f in os.listdir(class_dir) 
                         if f.endswith(('.jpg', '.jpeg', '.png'))]
                for img in images:
                    self.samples.append((os.path.join(class_dir, img), label))
        
        random.shuffle(self.samples)
        print(f"Loaded {len(self.samples)} images from {root_dir}")
        self.num_sequences = len(self.samples) // sequence_length
        
        if self.num_sequences == 0:
            print("WARNING: Not enough images! Need at least 30 per folder.")
            print("Add more images or reduce sequence_length.")
    
    def __len__(self):
        return max(1, self.num_sequences)
    
    def __getitem__(self, idx):
        if self.num_sequences == 0:
            indices = random.sample(range(len(self.samples)), 
                                  min(30, len(self.samples)))
        else:
            start_idx = idx * self.sequence_length
            indices = list(range(start_idx, 
                               min(start_idx + self.sequence_length, 
                                   len(self.samples))))
        
        sequence = []
        labels = []
        
        for i in indices:
            img_path, label = self.samples[i]
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
            
            sequence.append(image)
            labels.append(label)
        
        while len(sequence) < self.sequence_length:
            sequence.append(torch.zeros_like(sequence[0]))
            labels.append(labels[-1] if labels else 0)
        
        sequence_tensor = torch.stack(sequence[:self.sequence_length], dim=0)
        label = labels[0]
        
        return sequence_tensor, label