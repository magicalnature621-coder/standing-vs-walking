# Standing vs walking

A small PyTorch CNN classifies a tracked person's movement in fixed-camera video. It uses a motion image computed from the current frame and the frame five steps earlier. It requires video history and cannot classify a standalone photograph.

## Run in VS Code

Open the repository folder and run these commands in its terminal. Tested on Windows with Python 3.15, CPU and curl.

```powershell
python -m pip install -r requirements.txt
python download.py
python prepare.py
python train.py
python demo.py
python -m unittest -v
```

The repository includes the trained checkpoint and epoch log. Skip training to use them. The prepared Desktop copy already includes the data and demo.mp4.

For a live preview run `python demo.py --source 0`. Use a stationary camera and keep one upright person filling the center box. Press Q to exit. A video path also works instead of 0. The center box has no person detector or empty-scene class.

## Data and method

Data from the EC Funded [CAVIAR project/IST 2001 37540](https://homepages.inf.ed.ac.uk/rbf/CAVIAR/). The [dataset page](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/) specifies Creative Commons BY-SA. Source footage, crops and rendered video stay local. Adapted video and crops retain CC BY-SA.

OneShopOneWait1front supplies 80 examples per class for training. OneShopOneWait2front supplies 20 per class for validation. We sample evenly from eligible annotations taller than 55 pixels and taller than wide. In these waiting scenes we map inactive to Standing and walking to Walking. We exclude ambiguous active labels during preparation.

Each PNG stores the 40 × 80 color crop plus grayscale absolute difference in its fourth channel. Viewers may interpret that channel as transparency. Only the difference channel enters the three convolutional layers, global average pooling and two-class output. Training uses random horizontal flips, Adam, cross-entropy, batches of 16 and seed 42.

The demo processes the validation video at its original sequence order and writes 25 fps. XML supplies person boxes only for inference. Labels come from the CNN. The demo also includes movements excluded from training, forced into one of two classes.

## Results

Of 30 epochs, epoch 4 minimized validation cross-entropy (0.2232). Its training accuracy was 91.25% and validation accuracy was 87.5% (35/40).

| Actual | Predicted standing | Predicted walking |
| --- | ---: | ---: |
| Standing | 20 | 0 |
| Walking | 5 | 15 |

By epoch 30 training accuracy reached 100% while validation loss rose to 0.684. The checkpoint uses epoch 4. The validation set was used for model selection. There is no independent test score. Frames are correlated, both clips share a viewpoint, and each has just one stationary track. Camera shake, moving backgrounds, occlusion and small steps can cause errors. Evaluate on additional people and cameras before relying on this model.
