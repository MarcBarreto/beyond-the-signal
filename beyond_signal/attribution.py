import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import iou, object_precision

METHODS = ["saliency", "guidedbackprop", "gradcam", "gradient_shap", "integratedgradients", "inputxgradient"]


class FunctionModule(nn.Module):
    def __init__(self, function, model):
        super().__init__()
        self.function = function
        self.model = model

    def forward(self, x):
        return self.function(x)


def gradcam_vit(forward, x, layer):
    store = {}
    forward_hook = layer.register_forward_hook(lambda module, inputs, output: store.__setitem__("a", output))
    backward_hook = layer.register_full_backward_hook(
        lambda module, grad_input, grad_output: store.__setitem__("g", grad_output[0]))
    try:
        forward(x).sum().backward()
    finally:
        forward_hook.remove()
        backward_hook.remove()
    activations = store["a"][0, 1:].detach().float()
    gradients = store["g"][0, 1:].detach().float()
    side = int(round(activations.shape[0] ** 0.5))
    cam = F.relu((activations * gradients.mean(0, keepdim=True)).sum(-1)).reshape(1, 1, side, side)
    return F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]


def attribution_map(method, forward, x, gradcam_layer=None, vit=False, net=None):
    from captum.attr import GradientShap, GuidedBackprop, InputXGradient, IntegratedGradients, LayerGradCam, \
        Saliency

    x = x.clone().float().requires_grad_(True)
    baseline = torch.zeros_like(x)
    if method == "saliency":
        attribution = Saliency(forward).attribute(x, abs=True)
    elif method == "guidedbackprop":
        attribution = GuidedBackprop(FunctionModule(forward, net)).attribute(x)
    elif method == "gradient_shap":
        attribution = GradientShap(forward).attribute(x, baselines=baseline, n_samples=20)
    elif method == "integratedgradients":
        attribution = IntegratedGradients(forward).attribute(x, baselines=baseline, n_steps=50,
                                                             internal_batch_size=10)
    elif method == "inputxgradient":
        attribution = InputXGradient(forward).attribute(x)
    elif method == "gradcam":
        if vit:
            return gradcam_vit(forward, x, gradcam_layer).detach().cpu().numpy()
        cam = LayerGradCam(forward, gradcam_layer).attribute(x, relu_attributions=True)
        return F.interpolate(cam.float(), size=x.shape[-2:], mode="bilinear",
                             align_corners=False)[0, 0].detach().cpu().numpy()
    else:
        raise ValueError(f"Unknown attribution method: {method}")
    return attribution.detach().float().abs().sum(1)[0].cpu().numpy()


def topk_mask(attribution, k):
    flat = attribution.reshape(-1) + np.random.default_rng(0).uniform(0, 1e-12, attribution.size)
    mask = np.zeros(flat.size, bool)
    mask[np.argpartition(flat, -k)[-k:]] = True
    return mask.reshape(attribution.shape)


def yolo_functions(net, class_idx, image, noise, device):
    from .models.yolo import class_probabilities

    image_chw = np.array(image).transpose(2, 0, 1).astype(np.float32)
    attribution_input = torch.from_numpy(image_chw / 255.0)[None].to(device)

    def forward(batch):
        return class_probabilities(net(batch))[:, class_idx]

    def score_masked(mask):
        weights = mask[None].astype(np.float32)
        masked = image_chw * weights + (1 - weights) * noise
        masked = (masked - masked.min()) / (masked.max() - masked.min())
        with torch.no_grad():
            return float(forward(torch.from_numpy(masked)[None].float().to(device))[0])

    return forward, attribution_input, score_masked


def clip_functions(clip_model, text, image, fill):
    device = clip_model.device
    tokens = clip_model.processor(text=text, return_tensors="pt", padding=True).to(device)

    def to_pixels(picture):
        return clip_model.processor(images=picture, return_tensors="pt").pixel_values.to(device)

    def forward(pixels):
        return clip_model.model(pixel_values=pixels.to(clip_model.model.dtype), input_ids=tokens.input_ids,
                                attention_mask=tokens.attention_mask).logits_per_image[:, 0].float()

    picture = np.array(image.convert("RGB"))
    fill = np.clip(np.asarray(fill, dtype=np.float64), 0, 255).astype(np.uint8)

    def score_masked(mask):
        masked = np.where(mask[..., None], picture, fill).astype(np.uint8)
        with torch.no_grad():
            return float(forward(to_pixels(masked))[0])

    return forward, to_pixels(picture), score_masked


def evaluate_methods(image_key, ground_truth, kept_fraction, forward, attribution_input, score_masked,
                     methods=METHODS, gradcam_layer=None, vit=False, net=None, noise_type=None):
    height, width = ground_truth.shape
    k = int(round(kept_fraction * height * width))
    rows = []
    for method in methods:
        attribution = attribution_map(method, forward, attribution_input, gradcam_layer, vit, net)
        if attribution.shape != (height, width):
            attribution = F.interpolate(torch.tensor(attribution)[None, None].float(), size=(height, width),
                                        mode="bilinear", align_corners=False)[0, 0].numpy()
        mask = topk_mask(attribution, k)
        spread = float(attribution.max() - attribution.min())
        rows.append({"image_id": image_key, "method": method, "noise": noise_type, "kept_frac": mask.mean(),
                     "score_keep": score_masked(mask), "score_remove": score_masked(~mask),
                     "iou": iou(mask, ground_truth), "op": object_precision(mask, ground_truth),
                     "map_constant": spread <= 1e-6 * max(abs(attribution).max(), 1e-12)})
    return rows
