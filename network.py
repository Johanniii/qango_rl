import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """Deep Q-Network für Qango (6x6 Board)"""
    
    def __init__(self, state_size=36, action_size=36, hidden_size=128):
        super().__init__()
        
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)
        
        self.relu = nn.ReLU()
    
    def forward(self, x):
        """
        Args:
            x: Batch of states, shape [batch_size, 36] or [36]
        
        Returns:
            Q-values, shape [batch_size, 36] or [36]
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        q_values = self.fc3(x)
        return q_values