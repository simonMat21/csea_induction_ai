# Dating Bio Flag Detector

An AI-powered tool that analyzes dating app bios and classifies them based on potential red/yellow/green flags using a fine-tuned DistilBERT model.

## Features

- **Bio Classification**: Classifies dating bios into 5 categories:

  - `healthy` (🟢 Green)
  - `neutral` (🟢 Green)
  - `cringe` (🟡 Yellow)
  - `narcissistic` (🟡 Yellow)
  - `toxic` (🔴 Red)

- **Web Interface**: Simple Flask-based web UI for easy bio analysis
- **Confidence Scores**: Shows prediction confidence for each category

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Web Application

Run the Flask web server:

```bash
python app.py
```

Then open http://localhost:5000 in your browser.

### Command Line

For quick analysis via terminal:

```bash
python use.py
```

### Python API

```python
from predict import predict_bio

result = predict_bio("Your dating bio text here")
print(result)
# Returns: {'label': 'healthy', 'flag': 'green', 'confidence': 0.95, 'all_scores': {...}}
```

## Training

To train the model on your own data:

1. Prepare your data in `data.json` with the following format:

   ```json
   [
     {"text": "bio text here", "label": "healthy", "flag": "green"},
     ...
   ]
   ```

2. Run training:
   ```bash
   python train.py
   ```

The trained model will be saved to `./final_model/`.

## Project Structure

```
├── app.py              # Flask web application
├── predict.py          # Prediction/inference module
├── train.py            # Model training script
├── use.py              # CLI interface
├── data.json           # Training data
├── final_model/        # Trained model files
├── templates/          # HTML templates
│   └── index.html
└── requirements.txt    # Python dependencies
```

## Model

This project uses a fine-tuned [DistilBERT](https://huggingface.co/distilbert-base-uncased) model for sequence classification.

## License

MIT
