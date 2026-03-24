# Human Action Recognition — ConvLSTM vs LRCN

Comparing two deep learning approaches for classifying human actions in videos. Both models are trained on the UCF50 dataset (50 action classes, 6600+ videos).

## What this does

Takes a video as input, extracts 20 evenly-spaced frames, resizes them to 64x64, and feeds them through either a ConvLSTM or LRCN model to predict what action is being performed.

Two architectures are compared:
- **ConvLSTM** — uses convolutional LSTM cells that handle spatial and temporal info together
- **LRCN** — uses CNNs to extract spatial features per frame, then an LSTM to capture the temporal sequence

## Dataset

UCF50 — 50 action categories, 6600+ clips. Download it [here](https://www.crcv.ucf.edu/data/UCF50.php).

Actions include things like Baseball Pitch, Basketball, Fencing, Horse Race, Tai Chi, Diving, Drumming, Skiing, YoYo, etc.

## Results

| Model | Test Accuracy | Test Loss | Parameters | Epochs | Time/Epoch |
|-------|--------------|-----------|------------|--------|------------|
| ConvLSTM | 61.76% | 1.509 | 870K | 19 | ~900s |
| LRCN | 74.99% | 1.168 | 293K | 51 | ~48s |

LRCN wins on all fronts — better accuracy, fewer parameters, way faster to train.

ConvLSTM overfits badly (98% train vs 62% test). LRCN generalizes much better (95% train vs 75% test). Both models use early stopping with patience=15.

The prediction demo correctly classified a Fencing video.

## Setup

**Python 3.10 is required** (TensorFlow 2.10 doesn't work with newer versions).

1. Install [Python 3.10.11](https://www.python.org/ftp/python/3.10.11/python-3.10.11-amd64.exe) — make sure to check "Add Python to PATH"

2. Install dependencies:
```bash
python -m pip install -r requirements.txt
```

3. Get the UCF50 dataset, zip it as `UCF50.zip` (structure: `UCF50/<ClassName>/<videos>`) and place it in the same folder as the notebook.

4. Open `code.ipynb` in VS Code (with the Python extension) or Jupyter, select the Python 3.10 kernel, and hit Run All.

## Using the pretrained models

The `.h5` model files are included in the repo so you can skip training entirely:

```python
from tensorflow.keras.models import load_model

model = load_model("LRCN_model___Date_Time_2026_03_24__16_02_30___Loss_1.1676857471466064___Accuracy_0.7498503923416138.h5")

# then use predict_on_video() from the notebook
prediction = predict_on_video("your_video.mp4", 20)
print(prediction)
```

## All 50 action classes

```
BaseballPitch, Basketball, BenchPress, Biking, Billiards,
BreastStroke, CleanAndJerk, Diving, Drumming, Fencing,
GolfSwing, HighJump, HorseRace, HorseRiding, HulaHoop,
JavelinThrow, JugglingBalls, JumpRope, JumpingJack, Kayaking,
Lunges, MilitaryParade, Mixing, Nunchucks, PizzaTossing,
PlayingGuitar, PlayingPiano, PlayingTabla, PlayingViolin, PoleVault,
PommelHorse, PullUps, Punch, PushUps, RockClimbingIndoor,
RopeClimbing, Rowing, SalsaSpin, SkateBoarding, Skiing,
Skijet, SoccerJuggling, Swing, TaiChi, TennisSwing,
ThrowDiscus, TrampolineJumping, VolleyballSpiking, WalkingWithDog, YoYo
```

## Project structure

```
.
├── code.ipynb              # main notebook — training, evaluation, prediction
├── requirements.txt        # dependencies
├── UCF50.zip               # dataset (download separately, not in repo)
├── dataset/UCF50/          # extracted dataset (created when you run the notebook)
├── convlstm_model_*.h5     # trained ConvLSTM model
└── LRCN_model_*.h5         # trained LRCN model
```

## Built with

- TensorFlow/Keras — model building and training
- OpenCV — video reading and frame extraction
- NumPy, Matplotlib, scikit-learn

## References

- [UCF50 Dataset](https://www.crcv.ucf.edu/data/UCF50.php)
- [Convolutional LSTM Network — Shi et al., 2015](https://arxiv.org/abs/1506.04214)
- [Long-term Recurrent Convolutional Networks — Donahue et al., 2015](https://arxiv.org/abs/1411.4389)
