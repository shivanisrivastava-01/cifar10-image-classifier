"""
The CNN from the notebook, with two additions that fight overfitting:

- BatchNorm after every convolution (faster, more stable training)
- Dropout before the fully connected layers

The layer sizes are the same as the notebook: 3 conv blocks
(32 -> 64 -> 128 filters, 3x3 kernels, 2x2 max-pool) and FC 2048 -> 256 -> 10.
"""
import torch.nn as nn

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# Same normalisation as the notebook: Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),          # 32x32 -> 16x16

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),          # 16x16 -> 8x8

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),          # 8x8 -> 4x4
        )
        self.fc_layers = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(4 * 4 * 128, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)        # flatten
        return self.fc_layers(x)         # raw scores (logits) for the 10 classes
