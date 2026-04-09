import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import warnings
from spikingjelly.activation_based import neuron, functional, surrogate

class TemporalSNN(nn.Module):
    def __init__(self, input_dim: int = 63, hidden_dim: int = 128, 
                 num_classes: int = 7, num_layers: int = 2, 
                 dropout: float = 0.2):
        """
        Temporal Spiking Neural Network for sequence processing.
        
        Args:
            input_dim: Input feature dimension (default: 63 for 21 landmarks * 3 coordinates)
            hidden_dim: Hidden layer dimension
            num_classes: Number of output classes
            num_layers: Number of LSTM layers
            dropout: Dropout probability
            
        Raises:
            ValueError: If input dimensions are invalid
        """
        super().__init__()
        
        # Input validation
        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(f"input_dim must be a positive integer, got {input_dim}")
        if not isinstance(hidden_dim, int) or hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be a positive integer, got {hidden_dim}")
        if not isinstance(num_classes, int) or num_classes <= 0:
            raise ValueError(f"num_classes must be a positive integer, got {num_classes}")
        if not isinstance(num_layers, int) or num_layers <= 0:
            raise ValueError(f"num_layers must be a positive integer, got {num_layers}")
        if not (0 <= dropout < 1):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
            
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Input projection
        self.input_fc = nn.Linear(input_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, num_classes)
        
        # Initialize weights
        self._init_weights()
        
        # Weight initialization
        self._init_weights()
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name:
                if 'lstm' in name:
                    if param.dim() >= 2:
                        nn.init.orthogonal_(param)
                else:
                    nn.init.kaiming_normal_(param, mode='fan_in', nonlinearity='leaky_relu')
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
                if 'lstm' in name:  # Initialize LSTM forget gate bias to 1
                    n = param.size(0)
                    param.data[n//4:n//2].fill_(1.0)
    
    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of the TemporalSNN.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            lengths: Optional tensor of sequence lengths of shape (batch_size,)
            
        Returns:
            Output tensor of shape (batch_size, num_classes)
            
        Raises:
            ValueError: If input dimensions are invalid
            RuntimeError: If CUDA tensors are mixed with CPU tensors
        """
        # Input validation
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Input must be a torch.Tensor, got {type(x)}")
            
        if x.dim() != 3:
            raise ValueError(f"Input must be 3D (batch, seq_len, features), got {x.dim()}D")
            
        batch_size, seq_len, input_dim = x.size()
        
        if input_dim != self.input_dim:
            raise ValueError(
                f"Input feature dimension mismatch: expected {self.input_dim}, got {input_dim}"
            )
        
        # Project input
        x = self.input_fc(x)  # [batch_size, seq_len, hidden_dim]
        x = self.dropout(F.leaky_relu(x, 0.2))
        
        # Pack sequence if lengths are provided and more than one sequence
        if lengths is not None and len(lengths) > 1:
            # Sort sequences by length (descending)
            lengths, sort_idx = torch.sort(lengths, descending=True)
            x = x[sort_idx]
            
            # Pack the sequence
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=True)
            
            # LSTM
            packed_out, _ = self.lstm(packed)
            
            # Unpack the sequence
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out,
                batch_first=True,
                total_length=seq_len
            )
            
            # Unsort the sequences
            _, unsort_idx = sort_idx.sort()
            lstm_out = lstm_out[unsort_idx]
        else:
            # No packing, just pass through LSTM
            lstm_out, _ = self.lstm(x)
        
        # Use the last output for classification
        logits = self.fc(lstm_out[:, -1, :])
        return logits

class StaticSNN(nn.Module):
    def __init__(self, input_dim=63, hidden_dim=256, num_classes=26):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.lif1 = neuron.LIFNode(tau=2.0, surrogate_function=surrogate.ATan())
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.lif2 = neuron.LIFNode(tau=2.0, surrogate_function=surrogate.ATan())
        self.readout = nn.Linear(hidden_dim // 2, num_classes)
        
    def forward(self, x_seq):
        # x_seq: B x 1 x T x F (static) - handle batch dimension
        batch_size = x_seq.shape[0]
        functional.reset_net(self)
        
        T = x_seq.shape[2]
        total_spikes = torch.zeros(batch_size, self.fc2.out_features, device=x_seq.device)
        
        # Vectorize across batch and time
        for t in range(T):
            xt = x_seq[:, 0, t]  # B x F - process all batches at once
            h1 = self.lif1(self.fc1(xt))  # B x hidden
            h2 = self.lif2(self.fc2(h1))  # B x hidden//2
            total_spikes += h2
        
        logits = self.readout(total_spikes)
        return logits

class HybridSNN(nn.Module):
    def __init__(self, static_classes=26, dynamic_classes=6, hidden_dim=256):
        super().__init__()
        self.static_branch = StaticSNN(num_classes=static_classes, hidden_dim=hidden_dim)
        # Initialize dynamic branch with num_layers=2 to match the saved model
        self.dynamic_branch = TemporalSNN(num_classes=dynamic_classes, hidden_dim=hidden_dim, num_layers=2)
        self.mode = 'static'  # or 'dynamic'
        
    def set_mode(self, mode):
        assert mode in ['static', 'dynamic'], "Mode must be 'static' or 'dynamic'"
        self.mode = mode
        
    def forward(self, x_seq):
        if self.mode == 'static':
            return self.static_branch(x_seq)
        else:
            return self.dynamic_branch(x_seq)
