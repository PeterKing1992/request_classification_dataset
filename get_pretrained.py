import os

os.environ.setdefault("DISABLE_KERNEL_MAPPING", "1")

from transformers import AutoModel, AutoTokenizer


def get_pretrained_model():
    if os.path.isfile("distilbert_model/model.safetensors"):
        return AutoModel.from_pretrained("distilbert_model")

    model = AutoModel.from_pretrained(
        "distilbert/distilbert-base-uncased"
    )

    model.save_pretrained("distilbert_model")
    return model


def get_tokenizer():
    if os.path.isfile("distilbert_model/tokenizer.json"):
        return AutoTokenizer.from_pretrained("distilbert_model")

    tokenizer = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased", model_input_names=["input_ids", "attention_mask"])
    tokenizer.save_pretrained("distilbert_model")
    return tokenizer


if __name__ == "__main__":
    model = get_pretrained_model()
    tokenizer = get_tokenizer()
