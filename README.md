# Standing vs walking

Two small PyTorch CNNs classify a cropped person as standing or walking. The photo model needs only a single image. The motion model compares two frames taken five frames apart.

[Project report](docs/Report.pdf) · [Presentation](docs/Activity.pptx) · [Executed notebook](Activity.ipynb)

![Photo classifier running on a CAVIAR recording](docs/demo.gif)

The video uses CAVIAR boxes to locate people. Each label comes from the network. The webcam uses a fixed center box, so keep one upright person in view. Neither model detects an empty scene.

## Validation results

We used 80 crops per class for training and 20 per class for validation. The selected checkpoints minimize validation loss over 30 epochs.

| Model | Epoch | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Single photo | 25 | 92.5% | 0.935 | 0.925 | 0.925 |
| Motion | 4 | 87.5% | 0.900 | 0.875 | 0.873 |

![Actual and predicted counts](docs/matrices.png)

Both networks recognized every standing example. The photo model missed three walkers and the motion model missed five. The same validation clip informed the model design and checkpoint selection. Each clip contains just one stationary track and both share a camera angle. These results cannot establish accuracy on new subjects or cameras.

## Try the saved models

Use a Python 3.15 environment in the repository root. Tested on Windows with CPU and curl. Replace person.jpg with a tightly cropped full-body image.

```powershell
python -m pip install -r requirements.txt
python still.py person.jpg
python demo.py --source 0 --still
python demo.py --source 0
```

The photo command prints the label and an uncalibrated softmax score. Press Q to close a preview. Replace 0 with a video path to preview a recorded single-person stream.

## Reproduce the experiment

```powershell
python download.py
python prepare.py
python train.py --still
python train.py
python evaluate.py
python charts.py
python demo.py --still
python demo.py
python -m unittest -v
```

Skip both training commands to retain the included weights. The video commands write photo_demo.mp4 and demo.mp4. The tests require the prepared dataset and both rendered videos. Open Activity.ipynb in VS Code to inspect the model inputs and reproduce the validation metrics.

## How it works

OneShopOneWait1front supplies training data and OneShopOneWait2front supplies validation data. We sample eligible boxes taller than 55 pixels and taller than wide. In these waiting scenes we treat inactive as standing and exclude ambiguous active annotations from training. Video predictions cover all eligible boxes, including activity outside the two training labels.

The 40 × 80 PNG files contain color and an extra motion channel that viewers may interpret as transparency. The photo loader ignores that channel. It extracts vertical contours using a horizontal Sobel derivative after grayscale conversion and smoothing. Training includes shifts, noise, contrast changes and masked rows. The motion model uses grayscale absolute differences. Both use random flips, three convolutional layers, global average pooling, Adam, cross-entropy and seed 42.

![Accuracy and loss by epoch](docs/curves.png)

The dotted lines mark selected checkpoints. The initial photo experiment used full gradient magnitude on the lower half of each crop and reached 42.5% at minimum loss. Its log is preserved in baseline_history.csv. See [per-class metrics](metrics.json), [photo history](still_history.csv) and [motion history](history.csv).

## Data credit

Footage and annotations come from the EC Funded [CAVIAR project/IST 2001 37540](https://homepages.inf.ed.ac.uk/rbf/CAVIAR/). The [source archive](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/) specifies Creative Commons BY-SA. The crops, annotated previews and video adaptations retain CC BY-SA. Raw data and full videos stay local.
