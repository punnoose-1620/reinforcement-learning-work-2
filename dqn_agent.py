import torch
import random
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

class QNetwork(torch.nn.Module):
    def __init__(self, state_dim, action_dim, hidden=[128,128]):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.fc3 = nn.Linear(hidden[1], action_dim)

        # weight init
        nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity='relu')
        nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity='relu')
        nn.init.xavier_uniform_(self.fc3.weight)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

class DQNAgent:
    def __init__(self, state_dim, action_dim, device='cpu', lr=5e-4, gamma=0.99, batch_size=64, target_update=1000, buffer=None):
        self.device = torch.device(device)
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.policy_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.steps_done = 0
        self.buffer = buffer
        self.loss_fn = nn.SmoothL1Loss()

    def select_action(self, state, epsilon):
        # state: numpy array, shape (state_dim,)
        if random.random() < epsilon:
            return random.randrange(self.action_dim)
        else:
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                qvals = self.policy_net(state_t)
            action = qvals.argmax(dim=1).item()
            return action

    def store_transition(self, state, action, reward, next_state, done):
        if self.buffer is None:
            raise RuntimeError("ReplayBuffer not set for agent")
        self.buffer.push(state, action, reward, next_state, done)

    def optimize_model(self):
        if self.buffer is None or len(self.buffer) < self.batch_size:
            return None
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards_t = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # current Q
        q_values = self.policy_net(states_t).gather(1, actions_t)  # (batch,1)

        # target Q using target network
        with torch.no_grad():
            next_q_values = self.target_net(next_states_t).max(1)[0].unsqueeze(1)
            target_q = rewards_t + (1.0 - dones_t) * (self.gamma * next_q_values)

        loss = self.loss_fn(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        self.steps_done += 1
        # hard update of target net
        if self.steps_done % self.target_update == 0:
            self.update_target()
        return loss.item()

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path):
        """Save the policy network state dict to the specified path."""
        d = {
            'policy_state_dict': self.policy_net.state_dict(),
            'target_state_dict': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict()
        }
        torch.save(d, path)

    def load(self, path):
        """Load the policy network state dict from the specified path."""
        d = torch.load(path, map_location=self.device)
        
        # Handle both old format (direct state dict) and new format (dictionary)
        if isinstance(d, dict) and 'policy_state_dict' in d:
            # New format
            self.policy_net.load_state_dict(d['policy_state_dict'])
            self.target_net.load_state_dict(d.get('target_state_dict', d['policy_state_dict']))
            if 'optimizer' in d:
                try:
                    self.optimizer.load_state_dict(d['optimizer'])
                except Exception:
                    pass
        else:
            # Old format - direct state dict
            self.policy_net.load_state_dict(d)
            self.target_net.load_state_dict(d)
