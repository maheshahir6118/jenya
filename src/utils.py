import os
import urllib.request
import string
import torch
from torch.utils.data import Dataset

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DEFAULT_DATA_PATH = os.path.join("data", "shakespeare.txt")

def download_dataset(url=DATA_URL, dest_path=DEFAULT_DATA_PATH):
    """Downloads the text dataset from a URL if it doesn't already exist."""
    if os.path.exists(dest_path):
        print(f"Dataset already exists at: {dest_path}")
        return dest_path
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    print(f"Downloading dataset from {url}...")
    
    try:
        urllib.request.urlretrieve(url, dest_path)
        print(f"Dataset successfully downloaded and saved to: {dest_path}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        raise e
        
    return dest_path

def preprocess_text(text, remove_punctuation=True):
    """
    Cleans the input text:
    - Converts to lowercase.
    - Optionally removes punctuation.
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation if requested
    if remove_punctuation:
        # Create a translation table that maps all punctuation to None
        translator = str.maketrans("", "", string.punctuation)
        text = text.translate(translator)
        
        # Replace multiple spaces/newlines with a single space or preserve newline structure
        # In Shakespeare, newlines are important, but since we are removing punctuation,
        # we can replace newlines with spaces or keep them. Let's preserve simple spaces and single newlines.
        # But standard punctuation removal translates everything. Let's make sure we clean up excess whitespaces.
        text = " ".join(text.split())
        
    return text

def tokenize_text(text, token_type="char"):
    """
    Tokenizes the text into a list of characters or words.
    """
    if token_type == "char":
        return list(text)
    elif token_type == "word":
        return text.split()
    else:
        raise ValueError("token_type must be either 'char' or 'word'")

class Tokenizer:
    """
    A simple tokenizer that manages mapping between tokens (chars or words) and indices.
    """
    def __init__(self, tokens, token_type="char", max_vocab_size=10000):
        self.token_type = token_type
        self.max_vocab_size = max_vocab_size
        
        # Compute frequency of tokens to build vocabulary
        token_freq = {}
        for token in tokens:
            token_freq[token] = token_freq.get(token, 0) + 1
            
        # Sort tokens by frequency
        sorted_tokens = sorted(token_freq.items(), key=lambda x: x[1], reverse=True)
        
        # Add special tokens if we are using word-level tokenization
        self.special_tokens = []
        if token_type == "word":
            self.special_tokens = ["<PAD>", "<UNK>"]
            
        # Truncate vocabulary if necessary
        vocab_tokens = self.special_tokens + [token for token, freq in sorted_tokens]
        if len(vocab_tokens) > max_vocab_size:
            vocab_tokens = vocab_tokens[:max_vocab_size]
            
        self.vocab = vocab_tokens
        self.token2idx = {token: idx for idx, token in enumerate(self.vocab)}
        self.idx2token = {idx: token for idx, token in enumerate(self.vocab)}
        
        # Default fallback tokens
        self.unk_idx = self.token2idx.get("<UNK>", 0)
        self.pad_idx = self.token2idx.get("<PAD>", 0)
        
    @property
    def vocab_size(self):
        return len(self.vocab)
        
    def encode(self, tokens):
        """Converts a list of tokens to their corresponding indices."""
        return [self.token2idx.get(t, self.unk_idx) for t in tokens]
        
    def decode(self, indices):
        """Converts list of indices back to tokens."""
        tokens = [self.idx2token.get(idx, "<UNK>") for idx in indices]
        if self.token_type == "char":
            return "".join(tokens)
        else:
            return " ".join(tokens)

class TextDataset(Dataset):
    """PyTorch Dataset for generating training/validation inputs and labels."""
    def __init__(self, encoded_text, seq_length=100, step=3):
        self.encoded_text = encoded_text
        self.seq_length = seq_length
        self.step = step
        
        # Build sequences and next-token targets
        self.sequences = []
        self.targets = []
        
        for i in range(0, len(encoded_text) - seq_length, step):
            self.sequences.append(encoded_text[i : i + seq_length])
            self.targets.append(encoded_text[i + seq_length])
            
    def __len__(self):
        return len(self.sequences)
        
    def __getitem__(self, idx):
        # Convert to PyTorch Long Tensors
        x = torch.tensor(self.sequences[idx], dtype=torch.long)
        y = torch.tensor(self.targets[idx], dtype=torch.long)
        return x, y

def prepare_data(data_path, token_type="char", seq_length=100, step=3, remove_punctuation=True, max_vocab_size=10000):
    """
    Reads the dataset, preprocesses it, tokenizes it, builds the tokenizer,
    and returns the tokenized sequences and the tokenizer.
    """
    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()
        
    print(f"Original text length: {len(text)} characters")
    cleaned_text = preprocess_text(text, remove_punctuation=remove_punctuation)
    print(f"Cleaned text length: {len(cleaned_text)} characters")
    
    tokens = tokenize_text(cleaned_text, token_type=token_type)
    print(f"Total tokens ({token_type}): {len(tokens)}")
    
    tokenizer = Tokenizer(tokens, token_type=token_type, max_vocab_size=max_vocab_size)
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    
    encoded_text = tokenizer.encode(tokens)
    return encoded_text, tokenizer
