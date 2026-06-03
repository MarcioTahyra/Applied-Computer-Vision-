import torch.nn as nn

class CNN_Baseline(nn.Module):
    def __init__(self, num_classes=3):
        super(CNN_Baseline, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 2, kernel_size=11, padding=0),
            nn.MaxPool2d(6, 6)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2 * 9 * 9, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class CNN_Advanced(nn.Module):
    def __init__(self, num_classes=3):
        super(CNN_Advanced, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

print("Nova estrutura de modelos carregada. M1 agora foi severamente limitado.")