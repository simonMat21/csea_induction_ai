import json
import torch
import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, f1_score

# 1. Load Data
with open('data.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 2. Prepare Labels (Using 'label' field for more specific classification)
# Map labels to numeric IDs
label_to_id = {"healthy": 0, "neutral": 1, "cringe": 2, "narcissistic": 3, "toxic": 4}
id_to_label = {v: k for k, v in label_to_id.items()}

# Map labels to flags for display
label_to_flag = {
    "healthy": "green",
    "neutral": "green", 
    "cringe": "yellow",
    "narcissistic": "yellow",  # can be yellow or red depending on severity
    "toxic": "red"
}

# Add numeric labels to data (using 'label' field, rename original to avoid conflict)
for item in data:
    item["label_name"] = item["label"]  # Keep original label name
    item["label"] = label_to_id[item["label_name"]]  # Numeric label for training

# Convert to Hugging Face Dataset format
dataset = Dataset.from_list(data)
# Remove columns we don't need for training
dataset = dataset.remove_columns(["flag", "label_name"])

# Split into train and validation sets (80/20)
split_dataset = dataset.train_test_split(test_size=0.2, seed=42)
train_dataset = split_dataset["train"]
eval_dataset = split_dataset["test"]

print(f"Training samples: {len(train_dataset)}, Validation samples: {len(eval_dataset)}")

# 3. Tokenization
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True)

tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_eval = eval_dataset.map(tokenize_function, batched=True)

# 4. Initialize Model
num_labels = len(label_to_id)
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", 
    num_labels=num_labels,
    id2label=id_to_label,
    label2id=label_to_id
)

# 5. Define metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average='weighted')
    return {"accuracy": acc, "f1": f1}

# 6. Training Arguments (increased epochs, added evaluation)
args = TrainingArguments(
    output_dir="./bio-flag-detector",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,  # Smaller batch for better generalization
    per_device_eval_batch_size=8,
    num_train_epochs=15,  # More epochs for better learning
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_steps=10,
)

# 7. Train
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

trainer.train()

# 8. Save Model for your Backend
model.save_pretrained("./final_model")
tokenizer.save_pretrained("./final_model")

# Save label mappings for inference
import json as json_module
with open("./final_model/label_config.json", "w") as f:
    json_module.dump({
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "label_to_flag": label_to_flag
    }, f, indent=2)

print("\nTraining Complete!")
print("Labels:", label_to_id)
print("Label to Flag mapping:", label_to_flag)