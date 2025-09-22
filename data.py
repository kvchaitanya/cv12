import urllib.request
from pathlib import Path
from torchvision import datasets

# 1) Download from Google’s MNIST mirror (only needed first time)
urls = {
    "train-images-idx3-ubyte.gz": "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz": "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz",
}

raw_dir = Path("data/MNIST/raw")
raw_dir.mkdir(parents=True, exist_ok=True)

for fname, url in urls.items():
    fpath = raw_dir / fname
    if not fpath.exists():
        print(f"Downloading {fname} from {url}...")
        urllib.request.urlretrieve(url, fpath)
    else:
        print(f"{fname} already exists, skipping.")

# 2) Load MNIST
train = datasets.MNIST(root="data", train=True, download=True)
test = datasets.MNIST(root="data", train=False, download=True)

# 3) Save only a small subset (e.g. 100 train + 20 test images)
out = Path("data/mnist_small")
(out / "train").mkdir(parents=True, exist_ok=True)
(out / "test").mkdir(parents=True, exist_ok=True)

N_train = 100   # number of training images to save
N_test = 20     # number of test images to save

print(f"Saving {N_train} training images...")
for i, (img, label) in enumerate(train):
    if i >= N_train:
        break
    img_path = out / "train" / f"{i:05d}_{label}.png"
    img.save(img_path)

print(f"Saving {N_test} test images...")
for i, (img, label) in enumerate(test):
    if i >= N_test:
        break
    img_path = out / "test" / f"{i:05d}_{label}.png"
    img.save(img_path)

print("✅ Small dataset saved under", out.resolve())
