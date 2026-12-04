# %% [markdown]
# # Introduction to Deep Learning, Assignment 2, Task 2
# 
# **Group 67:** Angelos, Aladin, Aliena
# 
# # Introduction
# 
# The goal of this assignment is to learn how to use encoder-decoder recurrent neural networks (RNNs) in **PyTorch**. Specifically we will be dealing with a sequence-to-sequence problem and try to build recurrent models that can learn the principles behind simple arithmetic operations (**integer addition and subtraction**).
# 
# <img src="https://i.ibb.co/5Ky5pbk/Screenshot-2023-11-10-at-07-51-21.png" alt="Screenshot-2023-11-10-at-07-51-21" border="0" width="500">
# 
# When using the Lab Computers, download the Jupyter Notebook to one of the machines first.
# 
# If you want to use Google Colab, you should first copy this notebook and enable GPU runtime in 'Runtime -> Change runtime type -> Hardware acceleration -> GPU'.
# 

# %% [markdown]
# # Function definitions for creating the datasets
# 
# First we need to create our datasets that are going to be used for training our models.
# 
# In order to create image queries of simple arithmetic operations such as '15+13' or '42-10' we need to create images of '+' and '-' signs using the ***opencv*** library. We will use these operand signs together with the MNIST dataset to represent the digits.
# 

# %%
import random
import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy.ndimage import rotate
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import torchvision

# Set device (use GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

SEED = 67
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED) # Setting seed at start for the data generation and other steps that follow later

# %%
def generate_images(number_of_images=50, sign='-'):
    blank_images = np.zeros([number_of_images, 28, 28])  # Dimensionality matches the size of MNIST images (28x28)
    x = np.random.randint(12, 16, (number_of_images, 2)) # Randomized x coordinates
    y1 = np.random.randint(6, 10, number_of_images)       # Randomized y coordinates
    y2 = np.random.randint(18, 22, number_of_images)      # Randomized y coordinates

    for i in range(number_of_images): # Generate line coordinates
        cv2.line(blank_images[i], (y1[i], x[i,0]), (y2[i], x[i, 1]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '+':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '*':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
            blank_images[i] = rotate(blank_images[i], -50, reshape=False)
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '/':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
            blank_images[i] = rotate(blank_images[i], -50, reshape=False)

    return blank_images


# %%
def to_padded_chars(integer, max_len=3, pad_right=False):
    """
    Returns a string of len()=max_len, containing the integer padded with ' ' on either right or left side
    """
    length = len(str(integer))
    padding = (max_len - length) * ' '
    if pad_right:
        return str(integer) + padding
    else:
        return padding + str(integer)

def create_data(highest_integer, num_addends=2, operands=['+', '-']):
    """
    Creates the following data for all pairs of integers up to [1:highest integer][+/-][1:highest_integer]:

    @return:
    X_text: '51+21' -> text query of an arithmetic operation (5)
    X_img : Stack of MNIST images corresponding to the query (5 x 28 x 28) -> sequence of 5 images of size 28x28
    y_text: '72 ' -> answer of the arithmetic text query
    y_img : Stack of MNIST images corresponding to the answer (3 x 28 x 28) -> sequence of 3 images of size 28x28
    """
    num_indices = [np.where(MNIST_labels == i)[0] for i in range(10)]
    num_data = [MNIST_data[inds] for inds in num_indices]
    image_mapping = dict(zip(unique_characters[:10], num_data))
    image_mapping['-'] = generate_images()
    image_mapping['+'] = generate_images(sign='+')
    image_mapping['*'] = generate_images(sign='*')
    image_mapping[' '] = np.zeros([1, 28, 28])

    X_text = []
    X_img = []
    y_text = []
    y_img = []

    for i in range(highest_integer + 1):      # First addend
        for j in range(highest_integer + 1):  # Second addend
            for sign in operands: # Create all possible combinations of operands
                query_string = to_padded_chars(str(i) + sign + str(j), max_len=max_query_length, pad_right=True)
                query_image = []
                for n, char in enumerate(query_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    query_image.append(image_set[index].squeeze())

                result = eval(query_string)
                result_string = to_padded_chars(result, max_len=max_answer_length, pad_right=True)
                result_image = []
                for n, char in enumerate(result_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    result_image.append(image_set[index].squeeze())

                X_text.append(query_string)
                X_img.append(np.stack(query_image))
                y_text.append(result_string)
                y_img.append(np.stack(result_image))

    return np.stack(X_text), np.stack(X_img)/255., np.stack(y_text), np.stack(y_img)/255.


# %% [markdown]
# # Creating our data
# 
# The dataset consists of 20000 samples (additions and subtractions between all 2-digit integers) and they have two kinds of inputs and label modalities:
# 
#   **X_text**: strings containing queries of length 5: ['  1+1  ', '11-18', ...]
# 
#   **X_image**: a stack of images representing a single query, dimensions: [5, 28, 28]
# 
#   **y_text**: strings containing answers of length 3: ['  2', '156']
# 
#   **y_image**: a stack of images that represents the answer to a query, dimensions: [3, 28, 28]
# 

# %%
# Illustrate the generated query/answer pairs

unique_characters = '0123456789+- '       # All unique characters used in the queries (13 in total: digits 0-9, operands +, -, and space ' ')
highest_integer = 99                      # Highest value of integers contained in the queries

max_int_length = len(str(highest_integer))# Maximum number of characters in an integer
max_query_length = max_int_length * 2 + 1 # Maximum length of the query string (e.g. '22+10')
max_answer_length = 3                     # Maximum length of the answer string (e.g. '-98')

# Load MNIST dataset via torchvision
mnist_train = torchvision.datasets.MNIST(root='./data', train=True, download=True)
MNIST_data = mnist_train.data.numpy()
MNIST_labels = mnist_train.targets.numpy()

# Create the data
X_text, X_img, y_text, y_img = create_data(highest_integer)
print("Data shapes:")
print(f"X_text: {X_text.shape}, X_img: {X_img.shape}, y_text: {y_text.shape}, y_img: {y_img.shape}")

## Display sample query/answer pairs
def display_sample(n):
    labels = ['X_img:', 'y_img:']
    for i, data in enumerate([X_img, y_img]):
        plt.subplot(1, 2, i + 1)
        plt.axis('off')
        plt.title(labels[i])
        plt.imshow(np.hstack(data[n]), cmap='gray')
    print('='*50, f'\nQuery #{n}\n\nX_text: "{X_text[n]}" = y_text: "{y_text[n]}"')
    plt.show()

for _ in range(3):
    display_sample(np.random.randint(0, len(X_text)))


# %% [markdown]
# ## Helper functions
# 
# The functions below will help with input/output of the data (one-hot encoding and decoding).
# 

# %%
# One-hot encoding/decoding the text queries/answers so that they can be processed using RNNs

def encode_labels(labels, max_len=3):
    n = len(labels)
    length = len(labels[0])
    char_map = dict(zip(unique_characters, range(len(unique_characters))))
    one_hot = np.zeros([n, length, len(unique_characters)], dtype=np.float32)
    for i, label in enumerate(labels):
        for j, char in enumerate(label):
            one_hot[i, j, char_map[char]] = 1.0
    return torch.tensor(one_hot, dtype=torch.float32)

def decode_labels(logits_or_onehot):
    if isinstance(logits_or_onehot, torch.Tensor):
        pred = torch.argmax(logits_or_onehot, dim=2).cpu().numpy()
    else:
        pred = np.argmax(logits_or_onehot, axis=2)
    predicted = [''.join([unique_characters[i] for i in seq]) for seq in pred]
    return predicted

X_text_onehot = encode_labels(X_text)
y_text_onehot = encode_labels(y_text)

print(f"X_text_onehot shape: {X_text_onehot.shape}, y_text_onehot shape: {y_text_onehot.shape}")


# %% [markdown]
# ---
# ---
# ## NOTES 
# * `generate_images` generates different 28 x 28 pixel images with operators "+" and "-" (but also for * and /?)
# * `to_padded_chars` Pads the characters with '' a.k.a. spaces to make sure every answer query is a string of length 3.
# * `create_data` creates the dataset of arithmetic problems and their corresponding answers. The answers are stored as text and image
# * `display_sample` displays a random sample of the query/answer pairs
# * `encode_labels` (helper function) converts the text queries/answers into one-hot encoding representations so they can be processed using RNNs
# * `decode_labels` (helper function) converts model predictions or one-hot encoded sequences back to their corresponding characters
# 

# %% [markdown]
# ---
# ---
# 
# ## I. Text-to-Text RNN Model
# 
# The following code showcases how Recurrent Neural Networks (RNNs) are built using **PyTorch**. The architecture consists of:
# 
# 1. **Encoder LSTM:** Encodes the input sequence into a context vector (last hidden state).
# 2. **Decoder Context Repeat:** Repeats the context vector across the $T=3$ output time steps.
# 3. **Decoder LSTM:** Processes the repeated sequence into hidden states at each output time step.
# 4. **Linear Output Layer:** Projects the hidden state at each time step to class logits over the 13 unique characters.
# 
# <img src="https://i.ibb.co/NY7FFTc/Screenshot-2023-11-10-at-09-27-25.png" alt="Screenshot-2023-11-10-at-09-27-25" border="0" width="500">
# 

# %%
class Text2TextRNN(nn.Module):
    """
    Sequence-to-sequence RNN model for arithmetic queries in PyTorch
    """
    def __init__(self, vocab_size=len(unique_characters), hidden_size=256, max_target_len=max_answer_length, nr_layers = 1, dropout = 0.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_target_len = max_target_len
        
        # Encoder: reads query sequence of length 5
        self.encoder = nn.LSTM(input_size=vocab_size, hidden_size=hidden_size, num_layers = nr_layers, dropout = dropout, batch_first=True)
        
        # Decoder: receives context vector repeated for 3 output steps
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)
        
        # Output projection to character vocabulary logits
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        # x: (Batch, seq_len=5, vocab_size=13)
        _, (h_n, _) = self.encoder(x) # h_n: (nr of layers, Batch, hidden_size)
        
        # Format context vector as (Batch, 1, hidden_size) and repeat 3 times
        context = h_n[-1:].permute(1, 0, 2) # -1: to get the slice of the last layer
        decoder_input = context.repeat(1, self.max_target_len, 1) # (Batch, 3, hidden_size)
        
        # Decode
        decoder_out, _ = self.decoder(decoder_input) # (Batch, 3, hidden_size)
        logits = self.fc(decoder_out)                # (Batch, 3, vocab_size)
        return logits


# %%
def experiment_function(test_size = 0.25, random_state=67, epochs = 10, plot = False, verbose = False, table = False, nr_layers = 1, dropout = 0.0):
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_text_onehot, y_text_onehot, test_size=test_size, random_state=random_state
    )

    # Convert one-hot target tensors to integer class indices for CrossEntropyLoss: (N, 3)
    y_train_indices = torch.argmax(y_train, dim=2)
    y_test_indices = torch.argmax(y_test, dim=2)

    train_dataset = TensorDataset(X_train, y_train_indices)
    test_dataset = TensorDataset(X_test, y_test_indices)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    # Instantiate model, optimizer, and loss criterion
    model = Text2TextRNN(vocab_size=len(unique_characters), hidden_size=256, nr_layers = nr_layers, dropout = dropout).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    history = {"epoch": [], "loss": [], "train_seq_acc": [], "train_char_acc": [], "test_seq_acc": [], "test_char_acc": []}

    # Training loop
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            logits = model(batch_x) # (Batch, 3, 13)
            # Flatten batch and sequence dimensions for cross entropy
            loss = criterion(logits.view(-1, len(unique_characters)), batch_y.view(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)

        # Evaluate training and test accuracy on both sequence and character levels.
        model.eval()
        accs = {}
        for name, loader in [("train", train_loader), ("test", test_loader)]:
            correct_sequences = total_sequences = correct_chars = total_chars = 0
            with torch.no_grad():
                for batch_x, batch_y in loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    logits = model(batch_x)
                    preds = torch.argmax(logits, dim=2) # (Batch, 3)
                    correct_sequences += (preds == batch_y).all(dim=1).sum().item()
                    total_sequences += len(batch_x)
                    correct_chars += (preds == batch_y).sum().item()
                    total_chars += batch_y.numel()
            accs[name] = (correct_sequences / total_sequences, correct_chars / total_chars)

        history["epoch"].append(epoch + 1)
        history["loss"].append(total_loss / len(train_dataset))
        history["train_seq_acc"].append(accs["train"][0])
        history["train_char_acc"].append(accs["train"][1])
        history["test_seq_acc"].append(accs["test"][0])
        history["test_char_acc"].append(accs["test"][1])
        if verbose:
            print(f"Epoch {epoch+1}/{epochs} - Loss: {history['loss'][-1]:.4f} | "
                f"Train seq/char: {accs['train'][0]*100:.2f}%/{accs['train'][1]*100:.2f}% | "
                f"Test seq/char: {accs['test'][0]*100:.2f}%/{accs['test'][1]*100:.2f}%")

    if plot:
        train_split = round((1 - test_size) * 100)
        test_split = round(test_size * 100)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
        fig.suptitle(f"Train/test split {train_split}/{test_split}")

        axes[0].plot(history["epoch"], [a*100 for a in history["train_seq_acc"]], label="Train")
        axes[0].plot(history["epoch"], [a*100 for a in history["test_seq_acc"]], label="Test")
        axes[0].set_title("Sequence-level accuracy")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].legend()

        axes[1].plot(history["epoch"], [a*100 for a in history["train_char_acc"]], label="Train")
        axes[1].plot(history["epoch"], [a*100 for a in history["test_char_acc"]], label="Test")
        axes[1].set_title("Character-level accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()

        axes[0].set_ylim(0, 100)
        axes[1].set_ylim(0, 100)
        plt.tight_layout()
        plt.show()

    # Inspect predictions on sample queries
    model.eval()
    with torch.no_grad():
        test_logits = model(X_test.to(device))
    decoded_inputs = decode_labels(X_test)
    decoded_preds = decode_labels(test_logits)
    decoded_trues = decode_labels(y_test)

    if verbose:
        print("\nSample Predictions:")
        for query, pred, true in zip(decoded_inputs[:10], decoded_preds[:10], decoded_trues[:10]):
            status = "✓" if pred == true else "✗"
            print(f"Query: '{query}' | Predicted: '{pred}' | True: '{true}' [{status}]")

    failure_table = None
    if table:
        df = pd.DataFrame({"query": decoded_inputs, "pred": decoded_preds, "true": decoded_trues})

        df["seq_wrong"] = df["pred"] != df["true"]                                  # Sequence itself wrong
        df["negative"] = df["true"].str.strip().str.startswith("-")                 # negative true answer
        df["y_length"] = df["true"].str.strip().str.len()                           # 1, 2 or 3 (minus sign counts)
        df["operator"] = np.where(df["query"].str.contains(r"\+"), "addition", "subtraction")
        for k in range(3):
            df[f"wrong_pos{k+1}"] = [p[k] != t[k] for p, t in zip(df["pred"], df["true"])]

        # One tidy table: category | group | error_rate | n_errors | n
        parts = []
        for col, label in [("negative", "negative answer"), ("y_length", "answer length"), ("operator", "operator")]:
            g = df.groupby(col)["seq_wrong"].agg(error_rate="mean", n_errors="sum", n="count").reset_index()
            g = g.rename(columns={col: "group"})
            g["group"] = g["group"].astype(str)
            g.insert(0, "category", label)
            parts.append(g)

        pos_cols = ["wrong_pos1", "wrong_pos2", "wrong_pos3"]
        pos = pd.DataFrame({"category": "position (character level)",
                            "group": ["1st", "2nd", "3rd"],
                            "error_rate": df[pos_cols].mean().values,
                            "n_errors": df[pos_cols].sum().values,
                            "n": len(df)})
        failure_table = pd.concat(parts + [pos], ignore_index=True)

    return (model, X_test, y_test, history, failure_table)

# %% [markdown]
# ### Run experiments

# %% [markdown]
# Experiment 1: Three different splits for 100 epochs.

# %%
_, _, _, _, table50 = experiment_function(test_size=0.50, random_state=67, epochs=100, plot=True, verbose=False, table=True)
_, _, _, _, table75 = experiment_function(test_size=0.75, random_state=67, epochs=100, plot=True, verbose=False, table=True)
_, _, _, _, table90 = experiment_function(test_size=0.90, random_state=67, epochs=100, plot=True, verbose=False, table=True)

# %%
print(table50)
print(table75)
print(table90)

# %% [markdown]
# Experiment 2: Three different splits for 100 epochs with 2 layers.

# %%
_, _, _, _, table50nr2 = experiment_function(test_size=0.50, random_state=67, epochs=100, plot=True, verbose=False, table=True, nr_layers = 2)
_, _, _, _, table75nr2 = experiment_function(test_size=0.75, random_state=67, epochs=100, plot=True, verbose=False, table=True, nr_layers = 2)
_, _, _, _, table90nr2 = experiment_function(test_size=0.90, random_state=67, epochs=100, plot=True, verbose=False, table=True, nr_layers = 2)

# %%
print(table50nr2)
print(table75nr2)
print(table90nr2)

# %% [markdown]
# Experiment 3: Three different splits for 100 epochs with 2 layers and dropout set to 0.2.

# %%
_, _, _, _, table50nr3 = experiment_function(test_size=0.50, random_state=67, epochs=100, plot=True, verbose=False, table=True, nr_layers = 2, dropout = 0.2)
_, _, _, _, table75nr3 = experiment_function(test_size=0.75, random_state=67, epochs=100, plot=True, verbose=False, table=True, nr_layers = 2, dropout = 0.2)
_, _, _, _, table90nr3 = experiment_function(test_size=0.90, random_state=67, epochs=100, plot=True, verbose=False, table=True, nr_layers = 2, dropout = 0.2)

# %%
print(table50nr3)
print(table75nr3)
print(table90nr3)

# %% [markdown]
# ---
# ---
# 
# ## II. Image-to-Text RNN Model
# 
# In this task, your model receives a sequence of MNIST images ($5 \times 28 \times 28$) representing the arithmetic query and predicts the result as a text string (length 3).
# 
# **Hints:**
# - Construct an encoder that processes each image in the sequence using a CNN feature extractor (or linear layer) followed by an `nn.LSTM`.
# - The decoder can follow the same architecture as the Text-to-Text model to produce character logits.
# 

# %% [markdown]
# Instead of processing the one-hot encoded characters (B, 5, 13), the encoder has an image-based input now (B, 5, 28, 28)
# 
# We use a CNN to convert the image to vectors of features before passing it to the LSTM 

# %%
## Implemented and evaluated the Image-to-Text RNN model
class Image2TextRNN(nn.Module):
    def __init__(self, 
                 vocab_size = len(unique_characters), 
                 hidden_size = 256, 
                 feature_vector_size = 128, # Feature vector size to which images are converted
                 max_target_len = max_answer_length,
                 nr_layers = 1,
                 dropout = 0.0
                 ):
        
        super().__init__()

        self.vocab_size = vocab_size # vocab: "0123456789+- "
        self.hidden_size = hidden_size 
        self.feature_vector_size = feature_vector_size
        self.max_target_len = max_target_len

        # CNN: extract feature vectors from each 28x28 image
        self.cnn = nn.Sequential(
            # First layer
            nn.Conv2d(in_channels = 1, out_channels = 32, kernel_size = 3, stride = 1),
            nn.ReLU(),

            # Second layer 
            nn.Conv2d(32, 64, 3, 1),
            nn.ReLU(),

            # Pooling layer to reduce spatial dimensions
            nn.MaxPool2d(2),

            # Flatten feature map into a vector
            nn.Flatten(),

            # Project features to a 128-dimensional vector
            nn.Linear(9216, 128),
            nn.ReLU()
        )


        # Encoder: reads query sequence of length 5
        self.encoder = nn.LSTM(input_size = feature_vector_size, hidden_size = hidden_size, num_layers = nr_layers,
                               dropout = dropout, batch_first = True)

        # Decoder: receives context vector repeated for 3 output steps
        self.decoder = nn.LSTM(input_size = hidden_size, hidden_size = hidden_size, num_layers = nr_layers, 
                               dropout = dropout, batch_first = True)

        # Output projection to character vocabulary logits
        self.fc = nn.Linear(hidden_size, vocab_size)


    def forward(self, x):
        # x: (Batch, seq_len = 5, image height = 28, image width = 28)
        batch_size, seq_len, height, width = x.shape

        # Treat every image separately
        x = x.reshape(batch_size * seq_len, 1, height, width)

        # Get feature vector for each image
        feature_vector = self.cnn(x)
        feature_vector = feature_vector.reshape(batch_size, seq_len, self.feature_vector_size)

        # Encode
        _, (h_n, _) = self.encoder(feature_vector)

        # Format context vector as (Batch, 1, hidden_size) and repeat 3 times
        context = h_n[-1].unsqueeze(1) # Add dimension with size 1 so context vector shape (batch_size, 1, hidden_size)
        decoder_input = context.repeat(1, self.max_target_len, 1) # (Batch, 3, hidden_size)

        # Decode
        decoder_out, _ = self.decoder(decoder_input)
        logits = self.fc(decoder_out)

        return logits

# %% [markdown]
# Instead of having text strings as image input, we have image inputs. 

# %%
def experiment_image2text(test_size = 0.25, random_state=67, epochs = 10, plot = False, verbose = False, table = False, nr_layers = 1, dropout = 0.0, batch_size = 128):
    # Split into train and test sets
    X_train, X_test, y_train, y_test, X_train_text, X_test_text = train_test_split(
        X_img, y_text_onehot, X_text, test_size=test_size, random_state=random_state # X_img now as input 
    )

    # Convert images to float tensors
    X_train = torch.as_tensor(X_train, dtype = torch.float32)
    X_test = torch.as_tensor(X_test, dtype = torch.float32)

    # Convert one-hot target tensors to integer class indices for CrossEntropyLoss: (N, 3)
    y_train_indices = torch.argmax(y_train, dim=2)
    y_test_indices = torch.argmax(y_test, dim=2)

    train_dataset = TensorDataset(X_train, y_train_indices)
    test_dataset = TensorDataset(X_test, y_test_indices)

    train_loader = DataLoader(train_dataset, batch_size= batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size= batch_size, shuffle=False)

    # Instantiate model, optimizer, and loss criterion
    model = Image2TextRNN(vocab_size=len(unique_characters), hidden_size=256, feature_vector_size = 128, nr_layers = nr_layers, dropout = dropout).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    history = {"epoch": [], "loss": [], "train_seq_acc": [], "train_char_acc": [], "test_seq_acc": [], "test_char_acc": []}

    # Training loop
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            logits = model(batch_x) # (Batch, 3, 13)
            # Flatten batch and sequence dimensions for cross entropy
            loss = criterion(logits.reshape(-1, len(unique_characters)), batch_y.reshape(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)

        # Evaluate training and test accuracy on both sequence and character levels.
        model.eval()
        accs = {}
        for name, loader in [("train", train_loader), ("test", test_loader)]:
            correct_sequences = total_sequences = correct_chars = total_chars = 0
            with torch.no_grad():
                for batch_x, batch_y in loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    logits = model(batch_x)
                    preds = torch.argmax(logits, dim=2) # (Batch, 3)
                    correct_sequences += (preds == batch_y).all(dim=1).sum().item()
                    total_sequences += len(batch_x)
                    correct_chars += (preds == batch_y).sum().item()
                    total_chars += batch_y.numel()
            accs[name] = (correct_sequences / total_sequences, correct_chars / total_chars)

        history["epoch"].append(epoch + 1)
        history["loss"].append(total_loss / len(train_dataset))
        history["train_seq_acc"].append(accs["train"][0])
        history["train_char_acc"].append(accs["train"][1])
        history["test_seq_acc"].append(accs["test"][0])
        history["test_char_acc"].append(accs["test"][1])
        if verbose:
            print(f"Epoch {epoch+1}/{epochs} - Loss: {history['loss'][-1]:.4f} | "
                f"Train seq/char: {accs['train'][0]*100:.2f}%/{accs['train'][1]*100:.2f}% | "
                f"Test seq/char: {accs['test'][0]*100:.2f}%/{accs['test'][1]*100:.2f}%")

    if plot:
        train_split = round((1 - test_size) * 100)
        test_split = round(test_size * 100)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
        fig.suptitle(f"Train/test split {train_split}/{test_split}")

        axes[0].plot(history["epoch"], [a*100 for a in history["train_seq_acc"]], label="Train")
        axes[0].plot(history["epoch"], [a*100 for a in history["test_seq_acc"]], label="Test")
        axes[0].set_title("Sequence-level accuracy")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].legend()

        axes[1].plot(history["epoch"], [a*100 for a in history["train_char_acc"]], label="Train")
        axes[1].plot(history["epoch"], [a*100 for a in history["test_char_acc"]], label="Test")
        axes[1].set_title("Character-level accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()

        axes[0].set_ylim(0, 100)
        axes[1].set_ylim(0, 100)
        plt.tight_layout()
        plt.show()

    # Inspect predictions on sample queries
    model.eval()
    cpu_logits = []
    with torch.no_grad():
        for batch_x, _ in test_loader: # Process test set in batches
            batch_x = batch_x.to(device) 
            logits = model(batch_x)
            cpu_logits.append(logits.cpu()) # Store predictions in the CPU 
    test_logits = torch.cat(cpu_logits, dim = 0)

    decoded_inputs = X_test_text # Use original queries for the failures modes table 
    decoded_preds = decode_labels(test_logits)
    decoded_trues = decode_labels(y_test)

    if verbose:
        print("\nSample Predictions:")
        for query, pred, true in zip(decoded_inputs[:10], decoded_preds[:10], decoded_trues[:10]):
            status = "✓" if pred == true else "✗"
            print(f"Query: '{query}' | Predicted: '{pred}' | True: '{true}' [{status}]")

    failure_table = None
    if table:
        df = pd.DataFrame({"query": decoded_inputs, "pred": decoded_preds, "true": decoded_trues})

        df["seq_wrong"] = df["pred"] != df["true"]                                  # Sequence itself wrong
        df["negative"] = df["true"].str.strip().str.startswith("-")                 # negative true answer
        df["y_length"] = df["true"].str.strip().str.len()                           # 1, 2 or 3 (minus sign counts)
        df["operator"] = np.where(df["query"].str.contains(r"\+"), "addition", "subtraction")
        for k in range(3):
            df[f"wrong_pos{k+1}"] = [p[k] != t[k] for p, t in zip(df["pred"], df["true"])]

        # One tidy table: category | group | error_rate | n_errors | n
        parts = []
        for col, label in [("negative", "negative answer"), ("y_length", "answer length"), ("operator", "operator")]:
            g = df.groupby(col)["seq_wrong"].agg(error_rate="mean", n_errors="sum", n="count").reset_index()
            g = g.rename(columns={col: "group"})
            g["group"] = g["group"].astype(str)
            g.insert(0, "category", label)
            parts.append(g)

        pos_cols = ["wrong_pos1", "wrong_pos2", "wrong_pos3"]
        pos = pd.DataFrame({"category": "position (character level)",
                            "group": ["1st", "2nd", "3rd"],
                            "error_rate": df[pos_cols].mean().values,
                            "n_errors": df[pos_cols].sum().values,
                            "n": len(df)})
        failure_table = pd.concat(parts + [pos], ignore_index=True)

    return (model, X_test, y_test, history, failure_table)

# %% [markdown]
# Moved some test predictions to the CPU cause I was running out of memory...
# (also added batch_size in case it still breaks, so you could change it to like 64, but the default is 128)

# %% [markdown]
# Experiment for the three different test splits 

# %% [markdown]
# ### Run experiments

# %%
_, _, _, _, table50img = experiment_image2text(
    test_size= 0.50,
    epochs=50,
    nr_layers=1,
    dropout=0.0,
    plot=True,
    verbose= False,
    table=True
)
_, _, _, _, table75img = experiment_image2text(
    test_size= 0.75,
    epochs=50,
    nr_layers=1,
    dropout=0.0,
    plot=True,
    verbose= False,
    table=True
)
_, _, _, _, table90img = experiment_image2text(
    test_size= 0.90,
    epochs=50,
    nr_layers=1,
    dropout=0.0,
    plot=True,
    verbose= False,
    table=True
)

# %%
print(table50img)
print(table75img)
print(table90img)

# %%
_, _, _, _, table50img2 = experiment_image2text(
    test_size= 0.50,
    epochs=50,
    nr_layers=2,
    dropout=0.0,
    plot=True,
    verbose= False,
    table=True
)

# %%
print(table50img2)

# %%
_, _, _, _, table50img3 = experiment_image2text(
    test_size= 0.50,
    epochs=50,
    nr_layers=2,
    dropout=0.2,
    plot=True,
    verbose= False,
    table=True
)

# %%
print(table50img3)

# %% [markdown]
# ---
# ---
# 
# ## III. Text-to-Image RNN Model
# 
# In this task, your model receives a text query string ($5 \times 13$) as input and generates a sequence of 3 images ($3 \times 28 \times 28$) corresponding to the answer digits.
# 
# **Hints:**
# - Use a text LSTM encoder to produce a context vector.
# - The decoder can use `nn.LSTM` followed by deconvolutional layers (`nn.ConvTranspose2d`) to upscale feature maps into $28 \times 28$ images for each time step.
# 

# %% [markdown]
# We increase the feature maps from 7x7 to 14x14 to 28x28. To double the spatial dimensions, we chose the following parameters:
# - kernel_size = 4
# - stride = 2
# - padding = 1

# %%
## Implemented and evaluated the Text-to-Image RNN model
class Text2ImageRNN(nn.Module):
    def __init__(self, 
                 vocab_size = len(unique_characters), 
                 hidden_size = 256, 
                 max_target_len = max_answer_length,
                 nr_layers = 1,
                 dropout = 0.0
                 ):
        
        super().__init__() # Super idol de xiaorong 
 
        self.vocab_size = vocab_size # vocab: "0123456789+- "
        self.hidden_size = hidden_size 
        self.max_target_len = max_target_len

        # Encoder: reads query sequence of length 5
        self.encoder = nn.LSTM(input_size = vocab_size, hidden_size = hidden_size, 
                               num_layers = nr_layers, dropout = dropout, batch_first = True)

        # Decoder: receives context vector repeated for 3 output steps
        self.decoder = nn.LSTM(input_size = hidden_size, hidden_size = hidden_size, num_layers = nr_layers, 
                               dropout = dropout, batch_first = True)

        # Output projection to feature maps 
        self.fc = nn.Linear(hidden_size, 64 * 7 * 7) # 64 channels, each of size 7x7

        # Upscale feature maps to 28 x 28 images
        self.decoder_images = nn.Sequential(
            # Deconvolutional layer to upscale feature map 7x7 -> 14x14
            nn.ConvTranspose2d(64, 32, kernel_size = 4, stride = 2, padding = 1),
            nn.ReLU(), # For non-linearity

            # Second deconvolutional layer 14x14 -> 28x28
            nn.ConvTranspose2d(32, 1, kernel_size = 4, stride = 2, padding = 1),
            nn.Sigmoid() # Maps every pixel value to [0, 1]
        )


    def forward(self, x):
        # x: (Batch, seq_len = 5, vocab_size = 13)

        # Encode text
        _, (h_n, _) = self.encoder(x)

        # Format context vector
        context = h_n[-1].unsqueeze(1)
        decoder_input = context.repeat(1, self.max_target_len, 1) # (Batch, 3, hidden_size)

        # Decode
        decoder_out, _ = self.decoder(decoder_input)

        # Create feature maps
        features = self.fc(decoder_out)
        features = features.reshape(-1, 64, 7, 7)

        # Generate images
        images = self.decoder_images(features)
        images = images.reshape(-1, self.max_target_len, 28, 28)

        return images

# %% [markdown]
# For the text2image experiments, the following change things:
# - y_img as output
# - We don't do classification, so no more CrossEntropy loss. Use MSE loss
# - We can't really distinguish between sequence and character loss

# %%
def experiment_text2image(test_size = 0.25, random_state=67, epochs = 10, plot = False, verbose = False, table = False, nr_layers = 1, dropout = 0.0, batch_size = 128):
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test, X_train_text, X_test_text = train_test_split(
        X_text_onehot, y_img, X_text, test_size=test_size, random_state=random_state # y_img now as output 
    )

    # Convert input and target to float tensors
    X_train = torch.as_tensor(X_train, dtype = torch.float32)
    X_test = torch.as_tensor(X_test, dtype = torch.float32)
    y_train = torch.as_tensor(y_train, dtype = torch.float32)
    y_test = torch.as_tensor(y_test, dtype = torch.float32)

    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size= batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size= batch_size, shuffle=False)

    # Instantiate model, optimizer, and loss criterion
    model = Text2ImageRNN(vocab_size=len(unique_characters), hidden_size=256, nr_layers = nr_layers, dropout = dropout).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    history = {"epoch": [], "train_loss": [], "test_loss": []}

    # Training loop
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0 # Just like my brother's car 

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()

            predictions = model(batch_x)
            loss = criterion(predictions, batch_y) # Evaluate loss 

            # Backpropagation 
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_x)

        train_loss = total_loss / len(train_dataset)

        # Evaluate on test set 
        model.eval()
        test_loss = 0.0

        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)

                predictions = model(batch_x)
                loss = criterion(predictions, batch_y)

                test_loss += loss.item() * len(batch_x)

        test_loss = test_loss / len(test_dataset)

        # Store results
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)

        if verbose:
            print(
                f"Epoch {epoch+1}/{epochs} - Train loss: {train_loss} | Test loss: {test_loss}"
            )

    if plot:
        plt.figure(figsize = (5, 4))
        plt.plot(history["epoch"], history["train_loss"], label = "Train")
        plt.plot(history["epoch"], history["test_loss"], label = "Test")
        plt.xlabel("Epoch")
        plt.ylabel("MSE loss")
        plt.ylim(0.04, 0.12)  
        plt.title(f"Train/test split {round((1-test_size)*100)}/{round(test_size*100)}")
        plt.legend()
        plt.tight_layout()
        plt.show()

    # Generate predictions for the test set
    model.eval()
    predictions = []

    with torch.no_grad():
        for batch_x, _ in test_loader:
            batch_x = batch_x.to(device)
            batch_pred = model(batch_x)
            predictions.append(batch_pred.cpu())

    test_pred = torch.cat(predictions, dim = 0)

    return model, X_test, y_test, test_pred, history, X_test_text

# %% [markdown]
# ### Run experiments

# %%
_, X_test, y_test, predictions, history, X_test_text= experiment_text2image(test_size=0.50, epochs=50, plot=True, verbose = False)
_, X_test2, y_test2, predictions2, history2, X_test_text2= experiment_text2image(test_size=0.75, epochs=50, plot=True, verbose = False)
_, X_test3, y_test3, predictions3, history3, X_test_text3= experiment_text2image(test_size=0.90, epochs=50, plot=True, verbose = False)

# %% [markdown]
# Visualise some random test examples...

# %%
# Select a random test example
# sample_idx = np.random.randint(len(X_test))
sample_idx = 67 # Specific example so that on rerun the same example is shown, for generating examples unhashtag the above line and remove this one

# Plot generated and actual images
fig, ax = plt.subplots(1, 6, figsize=(9, 2))

fig.suptitle(f"Input query: {X_test_text[sample_idx]}")
fig.text(0.25, 0.78, "Actual images", ha="center")
fig.text(0.75, 0.78, "Generated images", ha="center")

for i in range(3):
    # Actual images
    ax[i].imshow(y_test[sample_idx, i].numpy(), cmap="gray")
    ax[i].axis("off")

    # Generated images
    ax[i+3].imshow(predictions[sample_idx, i].numpy(), cmap="gray")
    ax[i+3].axis("off")

plt.tight_layout()
plt.show()

# %%
# Select a random test example
# sample_idx = np.random.randint(len(X_test2))
sample_idx = 67 # Specific example so that on rerun the same example is shown, for generating examples unhashtag the above line and remove this one

# Plot generated and actual images
fig, ax = plt.subplots(1, 6, figsize=(9, 2))

fig.suptitle(f"Input query: {X_test_text2[sample_idx]}")
fig.text(0.25, 0.78, "Actual images", ha="center")
fig.text(0.75, 0.78, "Generated images", ha="center")

for i in range(3):
    # Actual images
    ax[i].imshow(y_test2[sample_idx, i].numpy(), cmap="gray")
    ax[i].axis("off")

    # Generated images
    ax[i+3].imshow(predictions2[sample_idx, i].numpy(), cmap="gray")
    ax[i+3].axis("off")

plt.tight_layout()
plt.show()

# %%
# Select a random test example
# sample_idx = np.random.randint(len(X_test3))
sample_idx = 67 # Specific example so that on rerun the same example is shown, for generating examples unhashtag the above line and remove this one

# Plot generated and actual images
fig, ax = plt.subplots(1, 6, figsize=(9, 2))

fig.suptitle(f"Input query: {X_test_text3[sample_idx]}")
fig.text(0.25, 0.78, "Actual images", ha="center")
fig.text(0.75, 0.78, "Generated images", ha="center")

for i in range(3):
    # Actual images
    ax[i].imshow(y_test3[sample_idx, i].numpy(), cmap="gray")
    ax[i].axis("off")

    # Generated images
    ax[i+3].imshow(predictions3[sample_idx, i].numpy(), cmap="gray")
    ax[i+3].axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### Run experiments

# %%
_, X_test4, y_test4, predictions4, history4, X_test_text4= experiment_text2image(test_size=0.75, epochs=50, plot=True, verbose = False, nr_layers = 2)


# %%
# Select a random test example
# sample_idx = np.random.randint(len(X_test3))
sample_idx = 67 # Specific example so that on rerun the same example is shown, for generating examples unhashtag the above line and remove this one

# Plot generated and actual images
fig, ax = plt.subplots(1, 6, figsize=(9, 2))

fig.suptitle(f"Input query: {X_test_text4[sample_idx]}")
fig.text(0.25, 0.78, "Actual images", ha="center")
fig.text(0.75, 0.78, "Generated images", ha="center")

for i in range(3):
    # Actual images
    ax[i].imshow(y_test4[sample_idx, i].numpy(), cmap="gray")
    ax[i].axis("off")

    # Generated images
    ax[i+3].imshow(predictions4[sample_idx, i].numpy(), cmap="gray")
    ax[i+3].axis("off")

plt.tight_layout()
plt.show()

# %%
_, X_test5, y_test5, predictions5, history5, X_test_text5= experiment_text2image(test_size=0.75, epochs=50, plot=True, verbose = False, nr_layers = 2, dropout = 0.2)


# %%
# Select a random test example
# sample_idx = np.random.randint(len(X_test3))
sample_idx = 67 # Specific example so that on rerun the same example is shown, for generating examples unhashtag the above line and remove this one

# Plot generated and actual images
fig, ax = plt.subplots(1, 6, figsize=(9, 2))

fig.suptitle(f"Input query: {X_test_text5[sample_idx]}")
fig.text(0.25, 0.78, "Actual images", ha="center")
fig.text(0.75, 0.78, "Generated images", ha="center")

for i in range(3):
    # Actual images
    ax[i].imshow(y_test5[sample_idx, i].numpy(), cmap="gray")
    ax[i].axis("off")

    # Generated images
    ax[i+3].imshow(predictions5[sample_idx, i].numpy(), cmap="gray")
    ax[i+3].axis("off")

plt.tight_layout()
plt.show()


