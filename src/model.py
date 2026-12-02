import torch.nn as nn


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ChineseCharacterCNN(nn.Module):

    def __init__(self, num_classes=100):
        super().__init__()

        self.features = nn.Sequential(
            conv_block(1, 32),      # 64 -> 32
            conv_block(32, 64),     # 32 -> 16
            conv_block(64, 128),    # 16 -> 8
            conv_block(128, 256),   # 8  -> 4
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),   # logits: sem Softmax e sem ReLU
        )

    def forward(self, x):
        return self.classifier(self.features(x))
