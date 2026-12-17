import torch
import torch.nn as nn

class CNNMARNet(nn.Module):
    def __init__(self, input_ch=3, n_feature=32, n_layers=5, kernel_size=3):
        super(CNNMARNet, self).__init__()
        
        padding = (kernel_size - 1) // 2
        layers = []
        
        # First layer
        layers.append(nn.Conv2d(input_ch, n_feature, kernel_size, padding=padding))
        layers.append(nn.ReLU(inplace=True))
        
        # Middle layers
        for _ in range(n_layers - 2):
            layers.append(nn.Conv2d(n_feature, n_feature, kernel_size, padding=padding))
            layers.append(nn.ReLU(inplace=True))
            
        # Output layer
        layers.append(nn.Conv2d(n_feature, 1, kernel_size, padding=padding))
        
        self.net = nn.Sequential(*layers)
        
        # Initialize weights (Xavier/Glorot initialization as in MATLAB code)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.net(x)


if __name__ == '__main__':
    # Test CNNMARNet model
    model = CNNMARNet(input_ch=1, n_feature=32, n_layers=5, kernel_size=3)
    x = torch.randn((2, 1, 256, 256))
    with torch.no_grad():
        y = model(x)
        print(f"CNNMARNet input shape: {x.shape}")
        print(f"CNNMARNet output shape: {y.shape}")