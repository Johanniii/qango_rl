import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque


class ReplayBuffer:
    """Experience Replay Buffer for DQN"""
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, next_valid_masks, reward, next_state, done):
        """Add experience (s, a, r, s', done) to buffer"""
        self.buffer.append((state, action, next_valid_masks, reward, next_state, done))
    
    def sample(self, batch_size):
        """Sample random batch and convert to tensors"""
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states, actions, next_valid_masks, rewards, next_states, dones = zip(*batch)
        
        states = torch.tensor(np.array(states), dtype=torch.float32)
        actions = torch.tensor(np.array(actions), dtype=torch.long)
        next_valid_masks = torch.tensor(np.array(next_valid_masks), dtype=torch.bool)
        rewards = torch.tensor(np.array(rewards), dtype=torch.float32)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32)
        dones = torch.tensor(np.array(dones), dtype=torch.float32)
        
        return states, actions, next_valid_masks, rewards, next_states, dones
    
    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """DQN Agent mit Online- und Target-Netzwerk"""
    
    def __init__(self, model, action_size=36, lr=1e-4, device="cuda"):
        self.action_size = action_size
        self.device = device
        
        # Netzwerke
        self.model = model.to(device)
        self.target_model = type(model)(state_size=36, action_size=action_size).to(device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()
        
        # Replay Buffer
        self.buffer = ReplayBuffer(capacity=50000)
        self.steps = 0
    
    def select_action(self, state_tensor, valid_actions, epsilon=0.1):
        """
        ε-greedy action selection mit Action-Masking
        
        Args:
            state_tensor: torch.Tensor, Shape [36]
            valid_actions: list[int], indices 0..35
            epsilon: exploration rate
        
        Returns:
            int: action index
        """
        if not valid_actions:
            raise ValueError("No valid actions available")
        if random.random() < epsilon:
            action = random.choice(valid_actions)
        else:
            with torch.no_grad():
                state_batch = state_tensor.unsqueeze(0).to(self.device)  # [1, 36]
                q_values = self.model(state_batch)
                if q_values.dim() == 2:  # [1,36]
                    q_values = q_values[0]  # [36]

                
                # Maskiere ungültige Aktionen
                mask = torch.full_like(q_values, -1e9)
                mask[valid_actions] = 0
                masked_q = q_values + mask
                
                action = int(torch.argmax(masked_q).item())
        if action not in valid_actions:
            action = random.choice(valid_actions) # achtung, ist das sinnvoll?
        return action
    def remember(self, state, action, next_valid_masks, reward, next_state, done):
        """Add experience to replay buffer"""
        self.buffer.push(state, action, next_valid_masks, reward, next_state, done)
    
    def train_step(self, batch_size=64, gamma=0.99):
        """
        Train on random batch from replay buffer
        
        Returns:
            loss: scalar loss or None if buffer too small
        """
        if len(self.buffer) < batch_size:
            return None
        
        states, actions, next_valid_masks, rewards, next_states, dones = self.buffer.sample(batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        next_valid_masks = next_valid_masks.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # Q-Werte für genommene Aktionen
        q_pred = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        with torch.no_grad():
            # 1) Online-Netz wählt nächste Aktion (maskiert)
            q_next_online = self.model(next_states)  # [B, A]
            q_next_online = q_next_online.masked_fill(~next_valid_masks, -1e9)
            next_actions = q_next_online.argmax(dim=1, keepdim=True)  # [B,1]

            # 2) Target-Netz bewertet genau diese Aktion
            q_next_target_all = self.target_model(next_states)  # [B, A]
            q_next = q_next_target_all.gather(1, next_actions).squeeze(1)  # [B]

            # optional robust bei terminal states
            q_next = q_next * (1.0 - dones)

            q_target = rewards + gamma * q_next        
        # Bellman MSE Loss
        loss = self.loss_fn(q_pred, q_target)
        
        # Backprop
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        
        self.steps += 1
        return loss.item()
    
    def update_target_network(self):
        """Hard update: θ_target ← θ"""
        self.target_model.load_state_dict(self.model.state_dict())
    
    def soft_update_target_network(self, tau=0.001):
        """Soft update: θ_target ← τ*θ + (1-τ)*θ_target"""
        for target_param, param in zip(self.target_model.parameters(), self.model.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)
    
    def save(self, path):
        """Save model state"""
        torch.save({
            'model': self.model.state_dict(),
            'target_model': self.target_model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'steps': self.steps
        }, path)
    
    def load(self, path):
        """Load model state"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model'])
        self.target_model.load_state_dict(checkpoint['target_model'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.steps = checkpoint['steps']
    
    def set_train(self):
        """Set model to training mode"""
        self.model.train()
    
    def set_eval(self):
        """Set model to evaluation mode"""
        self.model.eval()

