import os
import argparse
import json
import torch
from utils import Tokenizer
from model import LSTMTextGenerator

def load_model_and_tokenizer(checkpoint_path, tokenizer_path, device):
    """
    Loads the saved model state, hyperparameters, and tokenizer settings.
    """
    # 1. Load tokenizer configuration
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(f"Tokenizer configuration not found at {tokenizer_path}")
        
    with open(tokenizer_path, "r", encoding="utf-8") as f:
        tok_config = json.load(f)
        
    # Re-initialize Tokenizer
    tokenizer = Tokenizer(
        tokens=[], # Empty list since we load pre-sorted vocab directly
        token_type=tok_config["token_type"],
        max_vocab_size=tok_config["max_vocab_size"]
    )
    # Overwrite vocabulary mappings
    tokenizer.vocab = tok_config["vocab"]
    tokenizer.token2idx = {token: idx for idx, token in enumerate(tokenizer.vocab)}
    tokenizer.idx2token = {idx: token for idx, token in enumerate(tokenizer.vocab)}
    
    # 2. Load model checkpoint
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model checkpoint not found at {checkpoint_path}")
        
    checkpoint = torch.load(checkpoint_path, map_location=device)
    hparams = checkpoint["hyperparameters"]
    
    # Initialize Model with saved hyperparameters
    model = LSTMTextGenerator(
        vocab_size=hparams["vocab_size"],
        embedding_dim=hparams["embedding_dim"],
        hidden_dim=hparams["hidden_dim"],
        num_layers=hparams["num_layers"],
        dropout=hparams["dropout"]
    ).to(device)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    print(f"Loaded checkpoint from {checkpoint_path} (trained for {checkpoint['epoch']} epochs, val_loss: {checkpoint['val_loss']:.4f})")
    
    return model, tokenizer

def generate_text(model, tokenizer, device, seed_text, length=300, temperature=0.7):
    """
    Generates text starting from a seed string.
    
    Args:
        model: Trained LSTMTextGenerator.
        tokenizer: Tokenizer object.
        device: CPU or GPU.
        seed_text: String to start the generation.
        length: Number of tokens (chars or words) to generate.
        temperature: Controls creativity (randomness of selection).
        
    Returns:
        Generated string.
    """
    token_type = tokenizer.token_type
    
    # Preprocess seed text: lowercase and split if word-level
    seed_cleaned = seed_text.lower()
    if token_type == "word":
        import string
        # Clean seed punctuation to match training text preprocessing
        translator = str.maketrans("", "", string.punctuation)
        seed_cleaned = seed_cleaned.translate(translator)
        seed_tokens = seed_cleaned.split()
    else:
        # Punctuation cleaning for character-level seed
        import string
        translator = str.maketrans("", "", string.punctuation)
        seed_cleaned = seed_cleaned.translate(translator)
        seed_tokens = list(seed_cleaned)
        
    if not seed_tokens:
        # Fallback if seed got cleaned away entirely
        seed_tokens = [tokenizer.vocab[0]]
        
    encoded = tokenizer.encode(seed_tokens)
    generated = list(encoded)
    
    model.eval()
    
    # Use torch.no_grad to disable gradient computation (much faster generation)
    with torch.no_grad():
        hidden = None
        for _ in range(length):
            # Form input tensor with batch size 1
            input_tensor = torch.tensor([generated], dtype=torch.long).to(device)
            
            # Forward pass: get predicted logits for the next token
            logits, hidden = model(input_tensor, hidden)
            
            # Apply temperature scaling to logits
            # temperature < 1.0 makes distribution peakier (more deterministic, repetitive)
            # temperature > 1.0 makes distribution flatter (more random, diverse)
            logits = logits[0] / max(temperature, 1e-6)
            probabilities = torch.softmax(logits, dim=-1)
            
            # Sample next token index from categorical probability distribution
            next_idx = torch.multinomial(probabilities, 1).item()
            generated.append(next_idx)
            
    # Decode sequence of indices to human-readable string
    return tokenizer.decode(generated)

def main():
    parser = argparse.ArgumentParser(description="Generate text using trained LSTM model")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth", help="Path to checkpoint .pth file")
    parser.add_argument("--tokenizer_path", type=str, default="checkpoints/tokenizer.json", help="Path to tokenizer .json file")
    parser.add_argument("--seed", type=str, default="first citizen", help="Seed text to start generation")
    parser.add_argument("--length", type=int, default=300, help="Number of tokens to generate")
    parser.add_argument("--temp", type=float, default=0.7, help="Temperature for scaling logits (higher = more creative/random)")
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    try:
        model, tokenizer = load_model_and_tokenizer(args.checkpoint, args.tokenizer_path, device)
    except FileNotFoundError as e:
        print(f"Error loading model: {e}")
        print("Please run train.py first to train a model and save checkpoints.")
        return
        
    print(f"\nGenerating text with seed: '{args.seed}' | temperature: {args.temp}")
    print("-" * 50)
    generated_text = generate_text(
        model=model,
        tokenizer=tokenizer,
        device=device,
        seed_text=args.seed,
        length=args.length,
        temperature=args.temp
    )
    print(generated_text)
    print("-" * 50)

if __name__ == "__main__":
    main()
