import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import softmax

from ..masking import compose_float


def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class CifarResNet(nn.Module):
    def __init__(self, block=BasicBlock, num_blocks=(3, 4, 6, 3), num_classes=10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = conv3x3(3, 64)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        layers = []
        for layer_stride in [stride] + [1] * (num_blocks - 1):
            layers.append(block(self.in_planes, planes, layer_stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        out = F.avg_pool2d(out, 4)
        return self.linear(out.view(out.size(0), -1))


def resnet34_cifar(weights=None, device="cpu"):
    model = CifarResNet(BasicBlock, (3, 4, 6, 3), num_classes=10)
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.to(device).eval()


class CifarClassifier:
    def __init__(self, model, device):
        self.model = model
        self.device = device

    def logits(self, images):
        images = np.asarray(images, np.float32)
        if images.ndim < 4:
            images = np.expand_dims(images, axis=0)
        with torch.no_grad():
            return self.model(torch.from_numpy(images).to(self.device))

    def class_scores(self, images, class_idx):
        return softmax(self.logits(images).cpu().numpy(), 1)[:, class_idx].flatten()

    def predict(self, image):
        probabilities = F.softmax(self.logits(image), 1).cpu().numpy()[0]
        return int(probabilities.argmax()), probabilities


class CifarScorer:
    def __init__(self, classifier, image, class_idx, noise):
        self.classifier = classifier
        self.image = image
        self.class_idx = class_idx
        self.noise = noise
        self.size = (image.shape[1], image.shape[2])

    def score_image(self):
        return self.classifier.class_scores(self.image, self.class_idx)[0].item()

    def score_masks(self, masks):
        return self.classifier.class_scores(compose_float(self.image, masks, self.noise), self.class_idx)
