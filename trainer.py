import torch
import torch.nn as nn
import torch.optim as optim
from .neural_network import AbaloneNet
from .replay_buffer import ReplayBuffer
from .state_converter import abalone_grid_to_tensor, get_legal_moves_mask

class AbaloneTrainer:
    def __init__(self, model=None, buffer_capacity=10000):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model if model is not None else AbaloneNet()
        self.model = self.model.to(self.device)
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
        
    def collect_experience(self, board, move, reward, current_player):
        """Collects a single game experience"""
        # Convert board state to tensor
        state_tensor = abalone_grid_to_tensor(board, current_player)
        
        # Create policy target (one-hot encoded move)
        legal_moves_mask = get_legal_moves_mask(board, current_player)
        policy_target = torch.zeros_like(legal_moves_mask)
        policy_target[move] = 1.0
        
        # Add to replay buffer
        self.replay_buffer.add(state_tensor, policy_target, reward)

    def train(self, epochs=10, batch_size=64, lr=1e-3):
        """Trains the model on collected experiences"""
        self.model.train()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        policy_loss_fn = nn.CrossEntropyLoss()
        value_loss_fn = nn.MSELoss()

        for epoch in range(epochs):
            total_policy_loss = 0
            total_value_loss = 0
            batches = len(self.replay_buffer) // batch_size

            for _ in range(max(1, batches)):
                states, policy_targets, value_targets = self.replay_buffer.sample(batch_size)

                states = states.to(self.device)
                policy_targets = policy_targets.to(self.device)
                value_targets = value_targets.to(self.device)

                optimizer.zero_grad()
                policy_logits, values = self.model(states)

                policy_loss = policy_loss_fn(policy_logits, policy_targets.argmax(dim=1))
                value_loss = value_loss_fn(values, value_targets)

                loss = policy_loss + value_loss
                loss.backward()
                optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()

            avg_policy_loss = total_policy_loss / max(1, batches)
            avg_value_loss = total_value_loss / max(1, batches)
            print(f"Epoch {epoch+1}: Policy Loss = {avg_policy_loss:.3f}, Value Loss = {avg_value_loss:.3f}")

    def save_model(self, path):
        """Saves the model to disk"""
        torch.save(self.model.state_dict(), path)

    def load_model(self, path):
        """Loads the model from disk"""
        self.model.load_state_dict(torch.load(path))
        self.model = self.model.to(self.device)