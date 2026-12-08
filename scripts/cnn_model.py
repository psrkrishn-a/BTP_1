"""
CNN model per paper Section II:
- 2 conv layers, 64 channels each, kernels 2x2 and 3x3
- each conv -> ReLU -> BatchNorm -> MaxPool(2x2)
- dropout(0.5) after 2nd conv block
- linear layer -> 2 classes

Paper states linear input size 13376, but that depends on their exact STFT
config which we don't fully know. We compute the flattened size dynamically
from actual input shape so this works regardless of our STFT parameters.
"""
import torch
import torch.nn as nn


class CNNPathologyDetector(nn.Module):
    def __init__(self, input_shape=(1, 81, 50), dropout_p=0.5, n_classes=2):
        """
        input_shape: (channels, freq_bins, time_frames) of one STFT segment
        """
        super().__init__()

        self.conv1 = nn.Conv2d(1, 64, kernel_size=2)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(64, 64, kernel_size=3)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)

        self.dropout = nn.Dropout(dropout_p)

        # compute flattened size dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            feat = self._forward_conv(dummy)
            flat_dim = feat.view(1, -1).shape[1]

        self.flat_dim = flat_dim
        self.fc = nn.Linear(flat_dim, n_classes)

    def _forward_conv(self, x):
        x = self.pool1(self.bn1(torch.relu(self.conv1(x))))
        x = self.pool2(self.bn2(torch.relu(self.conv2(x))))
        return x

    def forward(self, x):
        x = self._forward_conv(x)
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        logits = self.fc(x)
        return logits


if __name__ == "__main__":
    # sanity check with a real-ish input shape
    model = CNNPathologyDetector(input_shape=(1, 81, 50))
    print(f"Flattened dim: {model.flat_dim} (paper reports 13376 for their own STFT config)")
    dummy = torch.randn(4, 1, 81, 50)
    out = model(dummy)
    print(f"Output shape: {out.shape}")  # expect (4, 2)
