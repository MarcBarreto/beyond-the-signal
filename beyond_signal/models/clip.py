import numpy as np
import torch
from PIL import Image

from ..masking import compose_uint8
from ..utils import get_device

DTYPES = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}


class ClipModel:
    def __init__(self, name="openai/clip-vit-base-patch32", backend="huggingface", pretrained=None,
                 dtype="float16", device=None):
        self.device = get_device(device)
        self.name = name
        self.backend = backend
        if backend == "huggingface":
            from transformers import CLIPModel, CLIPProcessor

            self.dtype = DTYPES[dtype]
            self.model = CLIPModel.from_pretrained(name, device_map=self.device, torch_dtype=self.dtype)
            self.processor = CLIPProcessor.from_pretrained(name)
        elif backend == "open_clip":
            import open_clip

            self.model, _, self.processor = open_clip.create_model_and_transforms(name, pretrained=pretrained)
            self.model.to(self.device)
            self.model.eval()
            self.tokenizer = open_clip.get_tokenizer(name)
        else:
            raise ValueError(f"Unknown CLIP backend: {backend}")

    def similarity(self, text, images):
        if self.backend == "huggingface":
            inputs = self.processor(text=text, images=images, return_tensors="pt", padding=True)
            inputs.to(self.device)
            with torch.no_grad():
                with torch.autocast(self.device):
                    outputs = self.model(**inputs)
            return outputs.logits_per_image, outputs.logits_per_text

        if isinstance(images, Image.Image):
            pixels = self.processor(images).unsqueeze(0).to(self.device)
        else:
            if isinstance(images, np.ndarray) and images.ndim == 4 and images.shape[1] == 3:
                images = images.transpose(0, 2, 3, 1)
            pixels = torch.stack([self.processor(Image.fromarray(image)) for image in images]).to(self.device)
        tokens = self.tokenizer(text).to(self.device)
        with torch.no_grad(), torch.autocast("cuda", enabled=self.device.startswith("cuda")):
            image_features = self.model.encode_image(pixels)
            text_features = self.model.encode_text(tokens)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            scores = (100 * image_features @ text_features.T).flatten()
        return scores, scores


class ClipScorer:
    def __init__(self, clip_model, image, text, noise):
        self.clip_model = clip_model
        self.image = image
        self.image_chw = np.array(image).transpose(2, 0, 1)
        self.text = text
        self.noise = noise
        self.size = (self.image_chw.shape[1], self.image_chw.shape[2])

    def score_image(self):
        logits_per_image, _ = self.clip_model.similarity(self.text, self.image)
        return logits_per_image[0].item()

    def masked_images(self, masks):
        return compose_uint8(self.image_chw, masks, self.noise)

    def score_masks(self, masks):
        _, logits_per_text = self.clip_model.similarity(self.text, self.masked_images(masks))
        if logits_per_text.dim() > 1:
            logits_per_text = logits_per_text[0]
        if logits_per_text.dtype == torch.bfloat16:
            logits_per_text = logits_per_text.float()
        return logits_per_text.cpu().numpy()
