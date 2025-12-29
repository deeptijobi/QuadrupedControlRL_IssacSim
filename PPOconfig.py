# network.py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

class TerrainAwareActorCritic(nn.Module):
    def __init__(self, state_dim=41, action_dim=12, hidden_dim=256):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Terrain encoder (3 → 16)
        self.terrain_encoder = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Linear(32, 16)
        )
        
        # Robot state encoder (30 → 64)
        self.robot_encoder = nn.Sequential(
            nn.Linear(30, 128),  # 24 joints + 3 orientation + 3 base_vel
            nn.ReLU(),
            nn.Linear(128, 64)
        )
        
        # IMU encoder (6 → 16)
        self.imu_encoder = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 16)
        )
        
        # Goal encoder (2 → 8)
        self.goal_encoder = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 8)
        )
        
        # Shared trunk (104 → 256)
        self.shared_trunk = nn.Sequential(
            nn.Linear(104, hidden_dim),  # 16+64+16+8 = 104
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Actor head (256 → 12)
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim, action_dim)
        )
        
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))
        
        # Critic head (256 → 1)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state):
        joint_pos = state[..., 0:12]      # 12
        joint_vel = state[..., 12:24]     # 12
        terrain = state[..., 24:27]       # 3
        accel = state[..., 27:30]         # 3
        gyro = state[..., 30:33]          # 3
        orientation = state[..., 33:36]   # 3
        goal_dist = state[..., 36:37]     # 1
        goal_angle = state[..., 37:38]    # 1
        base_vel = state[..., 38:41]      # 3
        
        terrain_feat = self.terrain_encoder(terrain)  # 3 → 16
        robot_state = torch.cat([joint_pos, joint_vel, orientation, base_vel], dim=-1)  # 12+12+3+3 = 30
        robot_feat = self.robot_encoder(robot_state)  # 30 → 64
        imu_state = torch.cat([accel, gyro], dim=-1)  # 3+3 = 6
        imu_feat = self.imu_encoder(imu_state)  # 6 → 16
        goal_state = torch.cat([goal_dist, goal_angle], dim=-1)  # 1+1 = 2
        goal_feat = self.goal_encoder(goal_state)  # 2 → 8
        combined = torch.cat([terrain_feat, robot_feat, imu_feat, goal_feat], dim=-1)  # 16+64+16+8 = 104
        shared_feat = self.shared_trunk(combined)
        action_mean = self.actor_mean(shared_feat)
        action_std = torch.exp(self.actor_log_std)
        value = self.critic(shared_feat)

        return action_mean, action_std, value
        
    
    def get_action(self, state, deterministic=False):
        if state.dim() == 1:
            state = state.unsqueeze(0)

        action_mean, action_std, value = self.forward(state)
        dist = Normal(action_mean, action_std)
    
        if deterministic:
            action = action_mean
        else:
            action = dist.sample()
        
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = value.squeeze(-1)
        
        return action, log_prob, value
    
    def evaluate_actions(self, state, action):
        action_mean, action_std, value = self.forward(state)
        dist = Normal(action_mean, action_std)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = value.squeeze(-1)
        
        return log_prob, entropy, value
    
class PPOConfig:
    state_dim = 41
    
    # State breakdown:
    # [0:12]   Joint positions (12) - from motor encoders
    # [12:24]  Joint velocities (12) - from motor encoders
    # [24:27]  Terrain classes (3) - from D435i camera + segmentation
    #          [left_class, center_class, right_class]
    # [27:30]  Linear acceleration (3) - from base IMU
    #          [ax, ay, az]
    # [30:33]  Angular velocity (3) - from base IMU
    # [33:36]  Orientation (3) - from base IMU (sensor fusion)
    #          [roll, pitch, yaw]
    # [36:37]  Goal distance (1) - computed
    # [37:38]  Goal direction/angle (1) - computed
    # [38:41]  Base velocity (3) - from ANYmal or computed from encoders
    #          [vx, vy, vz]
    
    action_dim = 12  # Joint position targets 
    max_episode_steps = 500
    
    # PPO Hyperparameters
    n_steps = 2048          # Steps to collect before update
    n_epochs = 10           # Optimization epochs per batch
    batch_size = 64         # Minibatch size
    learning_rate = 3e-4    # Learning rate
    
    gamma = 0.99            # Discount factor
    gae_lambda = 0.95       # GAE parameter
    
    clip_range = 0.2        # PPO clipping
    ent_coef = 0.01         # Entropy bonus
    vf_coef = 0.5           # Value loss weight
    max_grad_norm = 0.5     # Gradient clipping
    
    total_timesteps = 1_000_000
    eval_freq = 10_000
    save_freq = 50_000
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    log_dir = "./logs/ppo_anymal_terrain"
    model_save_path = "./models/ppo_anymal_terrain"

class RolloutBuffer:
    def __init__(self, buffer_size, state_dim, action_dim, device):
        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self.states = np.zeros((buffer_size, state_dim), dtype=np.float32)
        self.actions = np.zeros((buffer_size, action_dim), dtype=np.float32)
        self.rewards = np.zeros(buffer_size, dtype=np.float32)
        self.values = np.zeros(buffer_size, dtype=np.float32)
        self.log_probs = np.zeros(buffer_size, dtype=np.float32)
        self.dones = np.zeros(buffer_size, dtype=np.float32)
        self.advantages = None
        self.returns = None
        self.pos = 0
        self.full = False
    
    def add(self, state, action, reward, value, log_prob, done):
        # Store transition at current position
        self.states[self.pos] = state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.values[self.pos] = value
        self.log_probs[self.pos] = log_prob
        self.dones[self.pos] = done
        
        # Increment position
        self.pos += 1
        
        # Check if buffer is full
        if self.pos == self.buffer_size:
            self.full = True
    
    def compute_advantages_and_returns(self, last_value, gamma=0.99, gae_lambda=0.95):
        advantages = np.zeros(self.buffer_size, dtype=np.float32)
        gae = 0
        next_value = last_value
        
        for t in reversed(range(self.buffer_size)):
            # If episode ended, next_value = 0
            if self.dones[t]:
                next_value = 0
                gae = 0
            
            # TD error: δ_t = r_t + γ*V(s_{t+1}) - V(s_t)
            delta = self.rewards[t] + gamma * next_value - self.values[t]
            
            # GAE: A_t = δ_t + (γλ)*A_{t+1}
            gae = delta + gamma * gae_lambda * gae
            
            advantages[t] = gae
            next_value = self.values[t]
        
        # Returns: R_t = A_t + V(s_t)
        returns = advantages + self.values
        
        # Store for later use
        self.advantages = advantages
        self.returns = returns
        
        return advantages, returns
    
    def get(self):
        assert self.full, "Buffer must be full before retrieving data"
        assert self.advantages is not None, "Must compute advantages first"

        # Using torch.tensor() instead of torch.from_numpy(){WORKAROUND for Isaac Sim 2023 NumPy compatibility}
        data = {
            'states': torch.tensor(self.states, dtype=torch.float32, device=self.device),
            'actions': torch.tensor(self.actions, dtype=torch.float32, device=self.device),
            'old_values': torch.tensor(self.values, dtype=torch.float32, device=self.device),
            'old_log_probs': torch.tensor(self.log_probs, dtype=torch.float32, device=self.device),
            'advantages': torch.tensor(self.advantages, dtype=torch.float32, device=self.device),
            'returns': torch.tensor(self.returns, dtype=torch.float32, device=self.device),
        }
        
        return data
    
    def reset(self):
        self.pos = 0
        self.full = False
        self.advantages = None
        self.returns = None

if __name__ == "__main__":
    print("Testing RolloutBuffer...\n")
    
    buffer = RolloutBuffer(
        buffer_size=10,  
        state_dim=41,
        action_dim=12,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    )
    
    print(f"✅ Buffer created with size {buffer.buffer_size}")
    print(f"✅ Device: {buffer.device}\n")
    print("Adding transitions...")
    for i in range(10):
        state = np.random.randn(41)
        action = np.random.randn(12)
        reward = np.random.randn()
        value = np.random.randn()
        log_prob = np.random.randn()
        done = (i == 9)  # Last step is done
        
        buffer.add(state, action, reward, value, log_prob, done)
    
    print(f"✅ Added 10 transitions")
    print(f"✅ Buffer full: {buffer.full}\n")

    print("Computing advantages...")
    last_value = 0.0  # Terminal state
    advantages, returns = buffer.compute_advantages_and_returns(last_value)
    
    print(f"✅ Advantages shape: {advantages.shape}")
    print(f"✅ Returns shape: {returns.shape}")
    print(f"✅ Mean advantage: {advantages.mean():.4f}")
    print(f"✅ Mean return: {returns.mean():.4f}\n")
    print("Getting buffer data...")
    data = buffer.get()
    
    print(f"✅ States shape: {data['states'].shape}")
    print(f"✅ Actions shape: {data['actions'].shape}")
    print(f"✅ Advantages shape: {data['advantages'].shape}")
    print(f"✅ Returns shape: {data['returns'].shape}")
    print(f"✅ All data on device: {data['states'].device}\n")
    print("Resetting buffer...")

    buffer.reset()
    print(f"✅ Position reset: {buffer.pos}")
    print(f"✅ Buffer full: {buffer.full}")
    print(f"✅ Advantages cleared: {buffer.advantages is None}\n")
    
    print("="*50)
    print(" ALL BUFFER TESTS PASSED!")
    print("="*50)