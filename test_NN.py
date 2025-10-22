import torch
import torch.nn.functional as F
from torchvision import models, transforms

model = models.resnet18(weights="IMAGENET1K_V1").eval()

# Get feature maps from an intermediate layer
feature_extractor = torch.nn.Sequential(*list(model.children())[:-2])

# Compute deep feature maps for both logo and target image
logo_features = feature_extractor(logo_tensor)
image_features = feature_extractor(image_tensor)

# Perform normalized cross-correlation
corr = F.conv2d(image_features, logo_features)
