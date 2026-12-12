import torch
from torch import nn


class AudioCRNN(nn.Module):
    def __init__(self, mel_bins, time_steps, num_classes):
        super().__init__()
        self.mel_bins = mel_bins
        self.time_steps = time_steps
        blocks = []
        for in_channels, out_channels in ((1, 32), (32, 64), (64, 128)):
            blocks.extend((
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ))
        self.conv = nn.Sequential(*blocks, nn.Dropout2d(0.0))
        self.lstm = nn.LSTM(
            input_size=128 * (mel_bins // 8), hidden_size=128, num_layers=2,
            batch_first=True, bidirectional=True, dropout=0.0,
        )
        self.fc = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.0), nn.Linear(64, num_classes))

    def forward(self, x):
        x = x.reshape(-1, 1, self.mel_bins, self.time_steps)
        x = self.conv(x).permute(0, 3, 1, 2).flatten(2)
        _, (hidden, _) = self.lstm(x)
        return self.fc(torch.cat((hidden[-2], hidden[-1]), dim=1))


class AudioCNN(nn.Module):
    def __init__(self, reference):
        super().__init__()
        self.mel_bins = reference.mel_bins
        self.time_steps = reference.time_steps
        self.conv = reference.conv
        self.fc = reference.fc

    def forward(self, x):
        x = x.reshape(-1, 1, self.mel_bins, self.time_steps)
        x = self.conv(x)
        pooled = torch.cat((x.mean(dim=(-2, -1)), x.amax(dim=(-2, -1))), dim=1)
        return self.fc(pooled)
