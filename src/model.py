import torch
import torch.nn as nn

class LSTMTextGenerator(nn.Module):
    """
    An LSTM-based Neural Network for Text Generation.
    
    Architecture:
    1. Embedding Layer: Maps token indices to dense vectors.
    2. LSTM Layers: One or more LSTM layers to process the sequence and model temporal dependencies.
    3. Fully Connected (Dense) Layer: Maps the final LSTM hidden state output to class logits for each token.
    """
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, num_layers=2, dropout=0.2):
        super(LSTMTextGenerator, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # 1. Embedding Layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size, 
            embedding_dim=embedding_dim
        )
        
        # 2. LSTM Layers
        # If num_layers > 1, apply dropout between LSTM layers to prevent overfitting
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True
        )
        
        # 3. Output Fully Connected Layer
        self.fc = nn.Linear(
            in_features=hidden_dim,
            out_features=vocab_size
        )
        
    def forward(self, x, hidden=None):
        """
        Forward pass of the model.
        Args:
            x: Input tensor of shape (batch_size, sequence_length) containing token indices.
            hidden: Optional tuple (h_0, c_0) containing the initial hidden and cell state.
            
        Returns:
            logits: Output logits of shape (batch_size, vocab_size) representing predictions for the next token.
            hidden: Output hidden and cell states from the last LSTM layer, useful for text generation.
        """
        # x shape: (batch_size, seq_len)
        embedded = self.embedding(x)  # shape: (batch_size, seq_len, embedding_dim)
        
        # lstm_out shape: (batch_size, seq_len, hidden_dim)
        # hidden states: (num_layers, batch_size, hidden_dim)
        lstm_out, hidden = self.lstm(embedded, hidden)
        
        # We only need the prediction from the final time step of the sequence
        # lstm_out[:, -1, :] shape: (batch_size, hidden_dim)
        last_step_out = lstm_out[:, -1, :]
        
        # logits shape: (batch_size, vocab_size)
        logits = self.fc(last_step_out)
        
        return logits, hidden
    
    def init_hidden(self, batch_size, device):
        """Initializes hidden and cell states to zeros."""
        weight = next(self.parameters()).data
        hidden = (
            weight.new_zeros(self.num_layers, batch_size, self.hidden_dim).to(device),
            weight.new_zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        )
        return hidden
