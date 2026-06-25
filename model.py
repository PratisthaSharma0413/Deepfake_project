import torch
import torch.nn as nn
import torchvision.models as models

class DeepfakeDetector(nn.Module):
    
    def __init__(self, num_classes=2):
        super(DeepfakeDetector, self).__init__()
        
        print("Building Deepfake Detector Model...")
        
        self.cnn = models.resnext50_32x4d(pretrained=True)
        self.cnn.fc = nn.Identity()
        
        for param in self.cnn.parameters():
            param.requires_grad = False
        
        for param in self.cnn.layer4.parameters():
            param.requires_grad = True
        
        self.lstm = nn.LSTM(
            input_size=2048,
            hidden_size=512,
            num_layers=2,
            batch_first=True,
            dropout=0.5
        )
        
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
        print("Model built successfully!")
    
    def forward(self, x):
        batch_size, seq_len, C, H, W = x.shape
        
        x = x.view(batch_size * seq_len, C, H, W)
        features = self.cnn(x)
        features = features.view(batch_size, seq_len, -1)
        
        lstm_out, _ = self.lstm(features)
        final_out = lstm_out[:, -1, :]
        output = self.fc(final_out)
        
        return output