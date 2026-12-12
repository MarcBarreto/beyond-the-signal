import argparse
import json
import os

import joblib
import numpy as np
from tqdm import tqdm

from ..data.cifar10 import cifar10_test, clip_valid, load_item
from ..ga.attacker import SparsePerturbationAttacker
from ..ga.interpreter import RegionInterpreter
from ..metrics import spearman, topk_set
from ..models.resnet import CifarClassifier, CifarScorer, resnet34_cifar
from ..utils import CIFAR_MEAN, CIFAR_STD, get_device, ga_params, load_config, parse_id_ranges, \
    set_global_seed, substitution_image


class SensitivityExperiment:
    def __init__(self, classifier, dataset, config):
        self.classifier = classifier
        self.dataset = dataset
        self.config = config
        self.interpreter_params = ga_params(config["interpreter"])
        self.attacker_params = dict(config["attacker"])

    def predict(self, image):
        return self.classifier.predict(image)

    def explain(self, image, target, seed, noise):
        state = np.random.get_state()
        np.random.seed(seed)
        try:
            scorer = CifarScorer(self.classifier, image, target, noise)
            interpreter = RegionInterpreter(scorer, track_mean_map=True, **self.interpreter_params)
            _, best_mask, _, _ = interpreter.explain()
        finally:
            np.random.set_state(state)
        return (np.asarray(best_mask), interpreter.relevance_map.astype(float), interpreter.mean_map(),
                float(interpreter.score))

    @staticmethod
    def random_delta(support, shape, k, epsilon, rng):
        candidates = np.argwhere(np.broadcast_to(support.astype(bool)[None], shape))
        selected = candidates[rng.choice(len(candidates), size=min(k, len(candidates)), replace=False)]
        delta = np.zeros(shape, np.float32)
        delta[tuple(selected.T)] = rng.choice([-epsilon, epsilon], size=len(selected))
        return delta

    def evaluate(self, image_idx):
        seeds = list(self.config["seeds"])
        attack = self.attacker_params
        image, target = load_item(self.dataset, image_idx)
        noise = substitution_image(self.config["noise"], image.shape[1], image.shape[2], CIFAR_MEAN, CIFAR_STD)
        prediction, probabilities = self.predict(image)
        rng = np.random.default_rng(1000 + image_idx)

        original = [self.explain(image, target, seed, noise) for seed in seeds]
        reference_map = original[0][1]
        support = np.zeros(reference_map.shape, bool)
        support.flat[list(topk_set(reference_map, self.config["support_fraction"]))] = True

        np.random.seed(2000 + image_idx)
        attacker = SparsePerturbationAttacker(
            image=image, support=support, epsilon=attack["epsilon"], max_values=attack["max_values"],
            predict=self.predict, explain=lambda x: self.explain(x, target, seeds[0], noise)[1],
            reference_map=reference_map, similarity=spearman, num_iterations=attack["num_iterations"],
            num_individuals=attack["num_individuals"], select=attack["select"], project=clip_valid)
        best_fitness, delta = attacker.attack()
        attacked = clip_valid(image + delta)
        attacked_prediction, attacked_probabilities = self.predict(attacked)
        attacked_maps = [self.explain(attacked, target, seed, noise) for seed in seeds]

        random_maps = []
        for _ in range(self.config["n_random"]):
            for _ in range(self.config["max_tries"]):
                perturbed = clip_valid(image + self.random_delta(support, image.shape, attack["max_values"],
                                                                 attack["epsilon"], rng))
                if self.predict(perturbed)[0] == prediction:
                    random_maps.append([self.explain(perturbed, target, seed, noise) for seed in seeds])
                    break

        pack = lambda maps: [{"region": m[0].astype(np.uint8), "relevance_map": m[1], "mean_map": m[2],
                              "score": m[3]} for m in maps]
        return {"image_idx": image_idx, "target": target, "seeds": seeds, "pred_original": prediction,
                "pred_attacked": attacked_prediction, "prediction_preserved": attacked_prediction == prediction,
                "prob_target_original": float(probabilities[target]),
                "prob_target_attacked": float(attacked_probabilities[target]),
                "attack_best_fitness": float(best_fitness), "delta": delta,
                "delta_abs_max": float(np.abs(delta).max()), "delta_nonzero": int((delta != 0).sum()),
                "maps_original": pack(original), "maps_attacked": pack(attacked_maps),
                "maps_random": [pack(maps) for maps in random_maps]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cifar10.yaml")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--cifar-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--image-ids", default=None)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    image_ids = parse_id_ranges(args.image_ids or config["image_ids"])
    device = get_device(args.device)
    set_global_seed(50)
    classifier = CifarClassifier(resnet34_cifar(args.weights, device), device)
    dataset = cifar10_test(args.cifar_root, download=not args.no_download)
    experiment = SensitivityExperiment(classifier, dataset, config)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump({**vars(args), **config}, handle, indent=2, default=str)
    for image_idx in tqdm(image_ids, unit="image"):
        output = os.path.join(args.out, f"image_{image_idx}.joblib")
        if os.path.exists(output):
            continue
        try:
            joblib.dump(experiment.evaluate(image_idx), output, compress=3)
        except Exception as error:
            with open(os.path.join(args.out, "errors.log"), "a", encoding="utf-8") as handle:
                handle.write(f"{image_idx}\t{type(error).__name__}: {error}\n")


if __name__ == "__main__":
    main()
