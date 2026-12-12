import numpy as np
import torch
from torchvision import transforms

from ..masking import compose_float, min_max_batch
from ..utils import get_device

YOLO_WEIGHTS = {"YOLO11n": "yolo11n-cls.pt", "YOLO11m": "yolo11m-cls.pt", "YOLO11x": "yolo11x-cls.pt"}


def image_to_tensor(image, size=(224, 224)):
    transform = transforms.Compose([transforms.Resize(size), transforms.ToTensor()])
    return transform(image).unsqueeze(0)


def class_probabilities(output):
    probabilities = output if isinstance(output, torch.Tensor) else output[0]
    if not torch.allclose(probabilities.sum(1), torch.ones_like(probabilities.sum(1)), atol=1e-3):
        probabilities = probabilities.softmax(1)
    return probabilities


class YoloClassifier:
    def __init__(self, weights, device=None):
        from ultralytics import YOLO

        self.device = get_device(device)
        self.yolo = YOLO(YOLO_WEIGHTS.get(weights, weights), verbose=False)
        self.net = self.yolo.model
        self.net.eval()

    def predicted_class(self, image):
        result = self.yolo(image_to_tensor(image).to(self.device), verbose=False)[0]
        return result.probs.top1conf.item(), int(result.probs.top1)

    def class_scores(self, batch, class_idx):
        self.net.to(self.device)
        with torch.no_grad():
            output = self.net.predict(batch.to(self.device))
        logits = output if isinstance(output, torch.Tensor) else output[0]
        if logits.dim() > 1:
            logits = logits.squeeze(0)
        if logits.dim() > 1:
            return [logits[i][class_idx].item() for i in range(logits.size(0))]
        return logits[class_idx].item()

    def probabilities(self, batch):
        self.net.to(self.device)
        output = self.net(batch.to(self.device))
        return class_probabilities(output)


class YoloScorer:
    def __init__(self, classifier, image, class_idx, noise):
        self.classifier = classifier
        self.image = image
        self.image_chw = np.array(image).transpose(2, 0, 1)
        self.class_idx = class_idx
        self.noise = noise
        self.size = (self.image_chw.shape[1], self.image_chw.shape[2])

    def score_image(self):
        return self.classifier.class_scores(image_to_tensor(self.image), self.class_idx)

    def masked_images(self, masks):
        return min_max_batch(compose_float(self.image_chw, masks, self.noise))

    def score_masks(self, masks):
        batch = torch.tensor(self.masked_images(masks))
        return np.atleast_1d(np.asarray(self.classifier.class_scores(batch, self.class_idx), dtype=np.float64))
