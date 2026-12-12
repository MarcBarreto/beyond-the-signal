import argparse
import os
import shutil

DATASET = "markbarreto/custom-rival10"
WEIGHTS = "markbarreto/resnet_cifar10/pyTorch/default/1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data")
    parser.add_argument("--skip-rival10", action="store_true")
    parser.add_argument("--skip-weights", action="store_true")
    args = parser.parse_args()

    import kagglehub

    os.makedirs(args.out, exist_ok=True)
    if not args.skip_rival10:
        path = kagglehub.dataset_download(DATASET)
        target = os.path.join(args.out, "custom-rival10")
        if not os.path.exists(target):
            os.symlink(path, target, target_is_directory=True)
        print(f"RIVAL-10: {target} -> {path}")
    if not args.skip_weights:
        path = kagglehub.model_download(WEIGHTS)
        source = os.path.join(path, "resnet_cifar10.pth")
        target = os.path.join(args.out, "resnet_cifar10.pth")
        shutil.copy(source, target)
        print(f"ResNet-34 weights: {target}")


if __name__ == "__main__":
    main()
