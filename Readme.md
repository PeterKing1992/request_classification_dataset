## 1. Project Overview

This is a project that targets the goal of classifying customer string put of requests in a banking setting, then classify the result into one of the 77 categories defined by the BANKING77 dataset labels. Both RoBERTa and DistilBERT were used as a pretrained model, and then the encoded embeddings are passed to MLP for classification.

## 2. Installation

You will need `python3.11` installed then setup with commands

```bash
git lfs install
git lfs pull
pip install -r requirements.txt
```

## 3. Repo Structure

- `main.py` training entrypoint
- `training.py` the training pipeline and plotting
- `classifiers/` the classifier structures I experimented with
- `get_datasets.py` downloading the datasets from the internet
- `evaluate_external.py` use a trained model to evaluate its accuracy against external datasets otherthan BANKING77
- `demo.py` a demo script that once ran will ask you for text input and then use the model with highest accuracy to classify your request
- `plots/` the experiment results and their graphs. Each experiment produces accuracy curve, confusion matrix and loss_curve. Each folder with the suffix describes what architecture or methods like pooling, supcon, or if multiple seeds were used

## 4. For Training

you can execute `main.py` specifying a backbone and model architecture used as well as how many runs of different seeds you would like to experiment with. A full list of model names and the corresponding configuration can be found here.

If you specify with `--freeze-backbone` flag it will not be finetuning the encoder model and will only be focusing on the classifier head.

```bash
python main.py --backbone distilbert --model 1x384 --runs 3
python main.py --backbone roberta --model 1x384 --runs 5
python main.py --model attention --freeze-backbone --runs 3
```

| `--model` value | Supported backbones | What it does |
| --- | --- | --- |
| `linear` | DistilBERT, RoBERTa | Maps the CLS token directly to 77 class scores. Default for RoBERTa. |
| `1x192` | DistilBERT | Uses the CLS token and one hidden layer with 192 units. |
| `1x384` | DistilBERT, RoBERTa | Uses the CLS token and one hidden layer with 384 units. |
| `1x768` | DistilBERT | Uses the CLS token and one hidden layer with 768 units. Default for DistilBERT. |
| `2x384` | DistilBERT | Uses the CLS token and two hidden layers with 384 units each. |
| `attention` | DistilBERT, RoBERTa | Learns how much weight to give each non-padding token, then passes the weighted sum to the `1x384` classifier. |
| `fusion` | DistilBERT, RoBERTa | Learns how to combine the CLS token from each encoder layer, then passes the result to the `1x384` classifier. |
| `supcon` | DistilBERT, RoBERTa | Trains the `1x384` classifier with cross-entropy and supervised contrastive loss on the hidden layer features. |
| `linear_supcon` | DistilBERT | Uses a linear classifier with supervised contrastive loss on the CLS token. With a frozen encoder, only cross-entropy updates the classifier. |
| `roberta` | RoBERTa | Equivalent to `--backbone roberta --model linear`. |
| `"ROBERTA pooling"` | RoBERTa | Averages non-padding token embeddings before applying a linear classifier. Include the quotes and use the capitalization shown. |

## 5. To execute the demo script, will only need to run

```bash
python demo.py
```

## 6. To aggregate the statistics for the test on external data run the following

```bash
python calculate_results.py
```
