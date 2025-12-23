import torch
import json
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load the trained model and tokenizer
model = AutoModelForSequenceClassification.from_pretrained("./final_model")
tokenizer = AutoTokenizer.from_pretrained("./final_model")

# Load label mappings from saved config
config_path = "./final_model/label_config.json"
if os.path.exists(config_path):
    with open(config_path, "r") as f:
        config = json.load(f)
    id_to_label = {int(k): v for k, v in config["id_to_label"].items()}
    label_to_flag = config["label_to_flag"]
else:
    # Fallback defaults
    id_to_label = {0: "healthy", 1: "neutral", 2: "cringe", 3: "narcissistic", 4: "toxic"}
    label_to_flag = {
        "healthy": "green",
        "neutral": "green",
        "cringe": "yellow",
        "narcissistic": "red",
        "toxic": "red"
    }

def predict_bio(text):
    """
    Predict the label and flag for a dating bio text.
    
    Args:
        text: The bio text to analyze
    
    Returns:
        Dict with predicted label, flag, and confidence scores
    """
    # Tokenize the input
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
    
    # Get predictions
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)
    
    # Get the predicted class
    predicted_idx = torch.argmax(probabilities[0]).item()
    predicted_label = id_to_label[predicted_idx]
    predicted_flag = label_to_flag[predicted_label]
    confidence = probabilities[0][predicted_idx].item()
    
    # Get all class probabilities
    all_scores = {id_to_label[i]: round(probabilities[0][i].item(), 3) for i in range(len(id_to_label))}
    
    return {
        "label": predicted_label,
        "flag": predicted_flag,
        "confidence": round(confidence, 3),
        "all_scores": all_scores
    }


# Example usage
if __name__ == "__main__":
    test_bios = [
        "I love hiking and trying new restaurants. Looking for someone kind to share adventures with!",
        "6'2 because apparently that matters. Don't waste my time if you're not a 10.",
        "If you cross me, good luck finding my forgiveness. I block, move on, and never look back.",
        "I don't follow trends; trends follow me.",
    ]
    
    print("=" * 60)
    for bio in test_bios:
        print(f"\nBio: \"{bio}\"")
        print("-" * 40)
        result = predict_bio(bio)
        print(f"  Label: {result['label'].upper()}")
        print(f"  Flag: {result['flag'].upper()} ({result['confidence']*100:.1f}% confidence)")
        print(f"  All scores: {', '.join([f'{k}={v*100:.1f}%' for k,v in result['all_scores'].items()])}")
        print()
#         print()
