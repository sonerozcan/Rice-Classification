import torch
import torch.nn as nn


class RiceCNN(nn.Module):
    """
    Custom CNN for Rice Image Classification.
    5 sinif: Arborio, Basmati, Ipsala, Jasmine, Karacadag
    
    Mimari:
    - 4 Convolutional block (Conv2d + BatchNorm + ReLU + MaxPool)
    - 3 Fully Connected layer
    - Dropout regularization
    """

    def __init__(self, num_classes=5, image_size=128):
        super(RiceCNN, self).__init__()
        
        self.image_size = image_size

        # Convolutional Block 1: 3 -> 32 channels
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)  # size / 2
        )

        # Convolutional Block 2: 32 -> 64 channels
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)  # size / 4
        )

        # Convolutional Block 3: 64 -> 128 channels
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)  # size / 8
        )

        # Convolutional Block 4: 128 -> 256 channels
        self.conv_block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)  # size / 16
        )

        # Global Average Pooling - boyut bagimsiz hale getirir
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Fully Connected Layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.conv_block4(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


# Sinif isimleri
RICE_CLASSES = ['Arborio', 'Basmati', 'Ipsala', 'Jasmine', 'Karacadag']


def get_model(num_classes=5, image_size=128):
    """Model olustur ve dondur."""
    return RiceCNN(num_classes=num_classes, image_size=image_size)


if __name__ == "__main__":
    # Test
    model = RiceCNN(num_classes=5, image_size=128)
    x = torch.randn(1, 3, 128, 128)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    
    # Parametre sayisi
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Toplam parametre: {total_params:,}")

