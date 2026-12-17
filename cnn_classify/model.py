# ============================================================================
# File: model.py
# Date: 2025-03-11
# Author: TA
# Description: Model architecture.
# ============================================================================

import torch
import torch.nn as nn
import torchvision.models as models

class MyNet(nn.Module): 
    def __init__(self):
        super(MyNet, self).__init__()
        
        ################################################################
        # TODO:                                                        #
        # Define your CNN model architecture. Note that the first      #
        # input channel is 3, and the output dimension is 10 (class).  #
        ################################################################
         # Initial convolution block
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  # 32x32 maintained with padding
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)  # 16x16
        )
        
        # Second convolution block
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)  # 8x8
        )
        # Third convolution block with residual connection
        self.conv3_1 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )
        self.conv3_2 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )
        # 1x1 conv for residual connection dimension matching
        self.shortcut = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=1),
            nn.BatchNorm2d(256)
        )
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 10)
        )
        
        # Fourth block with global average pooling
        self.pool = nn.AdaptiveAvgPool2d(1)
        # pass

    def forward(self, x):

        ##########################################
        # TODO:                                  #
        # Define the forward path of your model. #
        ##########################################
        x = self.conv1(x)
        x = self.conv2(x)
        
        # Residual connection
        residual = self.shortcut(x)
        x = self.conv3_1(x)
        x = self.conv3_2(x) + residual
        
        x = self.pool(x)
        x = self.classifier(x)
        return x
        # pass
    
class ResNet18(nn.Module):
    def __init__(self):
        super(ResNet18, self).__init__()

        ############################################
        # NOTE:                                    #
        # Pretrain weights on ResNet18 is allowed. #
        ############################################

        # (batch_size, 3, 32, 32)
        # try to load the pretrained weights
        #self.resnet = models.resnet18(weights=None)  # Python3.8 w/ torch 2.2.1
        self.resnet = models.resnet18(models.ResNet18_Weights.IMAGENET1K_V1)
        # self.resnet = models.resnet18(pretrained=False)  # Python3.6 w/ torch 1.10.1
        # (batch_size, 512)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, 10)
        # (batch_size, 10)

        #######################################################################
        # TODO (optional):                                                     #
        # Some ideas to improve accuracy if you can't pass the strong         #
        # baseline:                                                           #
        #   1. reduce the kernel size, stride of the first convolution layer. # 
        #   2. remove the first maxpool layer (i.e. replace with Identity())  #
        # You can run model.py for resnet18's detail structure                #
        #######################################################################
        # Modify the first convolutional layer
        # Original: 7x7 kernel, stride=2, padding=3
        # Modified: 3x3 kernel, stride=1, padding=1 (better for 32x32 images)
        self.resnet.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        
        # Replace the maxpool layer with Identity (no pooling)
        self.resnet.maxpool = nn.Identity()
        
        # Adapt the final fully connected layer for 10 classes
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, 10)

        ############################## TODO End ###############################

    def forward(self, x):
        return self.resnet(x)
# Utility function to count parameters
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == '__main__':
    mynet = MyNet()
    resnet18 = ResNet18()

    print("=== MyNet Architecture ===")
    print(mynet)
    print(f"\nTotal trainable parameters in MyNet: {count_parameters(mynet)}\n")

    print("=== ResNet18 Architecture ===")
    print(resnet18)
    print(f"\nTotal trainable parameters in ResNet18: {count_parameters(resnet18)}")