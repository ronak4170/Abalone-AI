import random
from collections import deque
import torch

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def add(self, state_tensor, policy_target, value_target):
        """Adds a training sample"""
        self.buffer.append((state_tensor, policy_target, value_target))

    def sample(self, batch_size):
        """Returns a batch of (states, policy_targets, value_targets)"""
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
            
        batch = random.sample(self.buffer, batch_size)
        states, policies, values = zip(*batch)
        return (
            torch.stack(states),
            torch.stack(policies),
            torch.tensor(values, dtype=torch.float32).unsqueeze(1)
        )

    def __len__(self):
        return len(self.buffer)