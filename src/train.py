import os
import argparse
import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils import download_dataset, prepare_data, TextDataset, Tokenizer
from model import LSTMTextGenerator

def save_tokenizer_config(tokenizer, filepath):
    """Saves tokenizer vocabulary and configuration to a JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    config = {
        "token_type": tokenizer.token_type,
        "max_vocab_size": tokenizer.max_vocab_size,
        "vocab": tokenizer.vocab
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)
    print(f"Tokenizer configuration saved to: {filepath}")

def generate_sample(model, tokenizer, device, seed_text, gen_length=150, temperature=0.7):
    """Generates a text sample from the model during training for inspection."""
    model.eval()
    token_type = tokenizer.token_type
    
    # Process seed text
    if token_type == "char":
        seed_tokens = list(seed_text.lower())
    else:
        seed_tokens = seed_text.lower().split()
        
    encoded = tokenizer.encode(seed_tokens)
    
    # If the seed is shorter than the model context or needs padding/slicing,
    # we can pad or take the last elements. Let's make sure it's at least of length 1.
    if len(encoded) == 0:
        encoded = [0]
        
    generated = list(encoded)
    
    # We will generate tokens one by one
    with torch.no_grad():
        hidden = None
        for _ in range(gen_length):
            # Form input tensor
            input_tensor = torch.tensor([generated], dtype=torch.long).to(device)
            
            # Forward pass
            logits, hidden = model(input_tensor, hidden)
            
            # Apply temperature scaling
            logits = logits[0] / max(temperature, 1e-6)
            probabilities = torch.softmax(logits, dim=-1)
            
            # Sample from the distribution
            next_idx = torch.multinomial(probabilities, 1).item()
            generated.append(next_idx)
            
    # Decode and return
    return tokenizer.decode(generated)

def main():
    parser = argparse.ArgumentParser(description="Train an LSTM Text Generator")
    parser.add_argument("--data_path", type=str, default="data/shakespeare.txt", help="Path to raw dataset")
    parser.add_argument("--token_type", type=str, default="char", choices=["char", "word"], help="Tokenization level")
    parser.add_argument("--seq_length", type=str, default="100", help="Sequence length (number of input tokens)")
    parser.add_argument("--step", type=str, default="3", help="Step size for sliding window sequence extraction")
    parser.add_argument("--embedding_dim", type=str, default="128", help="Embedding dimension")
    parser.add_argument("--hidden_dim", type=str, default="256", help="LSTM hidden layer dimension")
    parser.add_argument("--num_layers", type=str, default="2", help="Number of LSTM layers")
    parser.add_argument("--dropout", type=str, default="0.2", help="Dropout probability")
    parser.add_argument("--batch_size", type=str, default="64", help="Batch size for training")
    parser.add_argument("--lr", type=str, default="0.001", help="Learning rate")
    parser.add_argument("--epochs", type=str, default="20", help="Number of epochs to train")
    parser.add_argument("--patience", type=str, default="5", help="Patience for early stopping")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--keep_punctuation", action="store_true", help="If set, do not remove punctuation from text")
    
    args = parser.parse_args()
    
    # Convert argument string fields to numeric values since argparse allows flexible override
    seq_length = int(args.seq_length)
    step = int(args.step)
    embedding_dim = int(args.embedding_dim)
    hidden_dim = int(args.hidden_dim)
    num_layers = int(args.num_layers)
    dropout = float(args.dropout)
    batch_size = int(args.batch_size)
    lr = float(args.lr)
    epochs = int(args.epochs)
    patience = int(args.patience)
    remove_punctuation = not args.keep_punctuation

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Dataset Loading & Preprocessing
    data_path = download_dataset(dest_path=args.data_path)
    encoded_text, tokenizer = prepare_data(
        data_path=data_path,
        token_type=args.token_type,
        seq_length=seq_length,
        step=step,
        remove_punctuation=remove_punctuation
    )
    
    # Save the tokenizer mappings
    tokenizer_path = os.path.join(args.checkpoint_dir, "tokenizer.json")
    save_tokenizer_config(tokenizer, tokenizer_path)
    
    # 2. Train/Validation Split (90% Train, 10% Validation)
    split_idx = int(len(encoded_text) * 0.90)
    train_encoded = encoded_text[:split_idx]
    val_encoded = encoded_text[split_idx:]
    
    train_dataset = TextDataset(train_encoded, seq_length=seq_length, step=step)
    val_dataset = TextDataset(val_encoded, seq_length=seq_length, step=step)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Number of training samples: {len(train_dataset)}")
    print(f"Number of validation samples: {len(val_dataset)}")
    
    # 3. Model Design
    model = LSTMTextGenerator(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout
    ).to(device)
    
    print(model)
    
    # Compile model equivalents: loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Setup directories
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_model_path = os.path.join(args.checkpoint_dir, "best_model.pth")
    
    # Early stopping variables
    best_val_loss = float("inf")
    epochs_no_improve = 0
    
    # Generate default seed text
    if args.token_type == "char":
        default_seed = "first citizen " if len(tokenizer.vocab) > 20 else tokenizer.vocab[0]
    else:
        default_seed = "first citizen"
        
    print(f"\nStarting training for {epochs} epochs...")
    
    for epoch in range(1, epochs + 1):
        # Training Phase
        model.train()
        train_loss = 0.0
        
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]")
        for x_batch, y_batch in train_bar:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            logits, _ = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_bar.set_postfix(loss=loss.item())
            
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation Phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                logits, _ = model(x_batch)
                loss = criterion(logits, y_batch)
                val_loss += loss.item()
                
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch} summary: Train Loss = {avg_train_loss:.4f} | Val Loss = {avg_val_loss:.4f}")
        
        # Check for improvement
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            # Save checkpoint
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'hyperparameters': {
                    'vocab_size': tokenizer.vocab_size,
                    'embedding_dim': embedding_dim,
                    'hidden_dim': hidden_dim,
                    'num_layers': num_layers,
                    'dropout': dropout,
                    'seq_length': seq_length,
                    'token_type': args.token_type
                }
            }, best_model_path)
            print(f"  --> Validation loss decreased. Saved checkpoint to {best_model_path}")
        else:
            epochs_no_improve += 1
            print(f"  --> No improvement in validation loss for {epochs_no_improve} epochs.")
            
        # Generative inspection
        sample_text = generate_sample(model, tokenizer, device, seed_text=default_seed, gen_length=100, temperature=0.7)
        print(f"  --> Sample output (temp=0.7): \"{sample_text}\"\n")
        
        # Early stopping trigger
        if epochs_no_improve >= patience:
            print(f"Early stopping triggered. Validation loss hasn't improved for {patience} epochs.")
            break
            
    print("Training finished!")
    print(f"Best Validation Loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    main()
