import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pandas as pd
import os
from surrogate_env_marl import SurrogateMARLEnv

device = torch.device("cpu")

# Hyperparameters for MATD3
HIDDEN_SIZE = 64
LR_ACTOR = 1e-4
LR_CRITIC = 1e-4
GAMMA = 0.99
TAU = 0.005
POLICY_NOISE = 0.2
NOISE_CLIP = 0.5
POLICY_FREQ = 2
SAVE_INTERVAL = 10
EPISODES = 1000
MAX_STEPS = 14400 # 2 Hours (dt=0.5s)

class MARLReplayBuffer:
    def __init__(self, capacity=200000):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action_h, action_c, reward_h, reward_c, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action_h, action_c, reward_h, reward_c, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        batch = np.random.choice(len(self.buffer), batch_size, replace=False)
        state, ah, ac, rh, rc, next_state, done = map(np.stack, zip(*[self.buffer[i] for i in batch]))
        return state, ah, ac, rh, rc, next_state, done

    def __len__(self):
        return len(self.buffer)

# Standard 1D Actor (Used for both Heater and Cooler individually)
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim=1):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, HIDDEN_SIZE)
        self.fc2 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.action_head = nn.Linear(HIDDEN_SIZE, action_dim)

    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        return torch.sigmoid(self.action_head(x)) # Bounded [0, 1]

# Centralized Critic (Observes State + BOTH Actions)
class CentralizedCritic(nn.Module):
    def __init__(self, state_dim, action_dim_h=1, action_dim_c=1):
        super(CentralizedCritic, self).__init__()
        
        # Q1 architecture
        self.fc1 = nn.Linear(state_dim + action_dim_h + action_dim_c, HIDDEN_SIZE)
        self.fc2 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.q1_head = nn.Linear(HIDDEN_SIZE, 1)

        # Q2 architecture
        self.fc3 = nn.Linear(state_dim + action_dim_h + action_dim_c, HIDDEN_SIZE)
        self.fc4 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.q2_head = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, state, action_h, action_c):
        sa = torch.cat([state, action_h, action_c], dim=1)
        
        q1 = torch.relu(self.fc1(sa))
        q1 = torch.relu(self.fc2(q1))
        q1 = self.q1_head(q1)
        
        q2 = torch.relu(self.fc3(sa))
        q2 = torch.relu(self.fc4(q2))
        q2 = self.q2_head(q2)
        
        return q1, q2

    def Q1(self, state, action_h, action_c):
        sa = torch.cat([state, action_h, action_c], dim=1)
        q1 = torch.relu(self.fc1(sa))
        q1 = torch.relu(self.fc2(q1))
        q1 = self.q1_head(q1)
        return q1

class MATD3System:
    def __init__(self, state_dim=8):
        self.gamma = GAMMA
        self.tau = TAU
        self.policy_noise = POLICY_NOISE
        self.noise_clip = NOISE_CLIP
        self.policy_freq = POLICY_FREQ
        self.total_it = 0
        
        # Twin Decentralized Actors
        self.actor_H = Actor(state_dim).to(device)
        self.actor_H_target = Actor(state_dim).to(device)
        self.actor_H_target.load_state_dict(self.actor_H.state_dict())
        self.optimizer_H = optim.Adam(self.actor_H.parameters(), lr=LR_ACTOR)
        
        self.actor_C = Actor(state_dim).to(device)
        self.actor_C_target = Actor(state_dim).to(device)
        self.actor_C_target.load_state_dict(self.actor_C.state_dict())
        self.optimizer_C = optim.Adam(self.actor_C.parameters(), lr=LR_ACTOR)

        # Separate Critics for separate reward objectives, but both are CENTRALIZED (know both actions)
        self.critic_H = CentralizedCritic(state_dim).to(device)
        self.critic_H_target = CentralizedCritic(state_dim).to(device)
        self.critic_H_target.load_state_dict(self.critic_H.state_dict())
        self.optimizer_critic_H = optim.Adam(self.critic_H.parameters(), lr=LR_CRITIC)
        
        self.critic_C = CentralizedCritic(state_dim).to(device)
        self.critic_C_target = CentralizedCritic(state_dim).to(device)
        self.critic_C_target.load_state_dict(self.critic_C.state_dict())
        self.optimizer_critic_C = optim.Adam(self.critic_C.parameters(), lr=LR_CRITIC)

        self.memory = MARLReplayBuffer()
        self.batch_size = 256

    def get_actions(self, state, evaluate=False, current_noise=0.1):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        self.actor_H.eval()
        self.actor_C.eval()
        with torch.no_grad():
            ah_tensor = self.actor_H(state)
            ac_tensor = self.actor_C(state)
            
            ah = ah_tensor.cpu().numpy()[0][0] # Extract batch then extract single action value
            ac = ac_tensor.cpu().numpy()[0][0]
            
        self.actor_H.train()
        self.actor_C.train()
        
        if not evaluate:
            noise_h = np.random.normal(0, current_noise)
            noise_c = np.random.normal(0, current_noise)
            ah = np.clip(ah + noise_h, 0.0, 1.0)
            ac = np.clip(ac + noise_c, 0.0, 1.0)
            
        return float(ah), float(ac)

    def update(self):
        if len(self.memory) < self.batch_size:
            return

        self.total_it += 1

        state, ah, ac, rh, rc, next_state, done = self.memory.sample(self.batch_size)

        state = torch.FloatTensor(state).to(device)
        ah = torch.FloatTensor(ah).unsqueeze(1).to(device)
        ac = torch.FloatTensor(ac).unsqueeze(1).to(device)
        rh = torch.FloatTensor(rh).unsqueeze(1).to(device)
        rc = torch.FloatTensor(rc).unsqueeze(1).to(device)
        next_state = torch.FloatTensor(next_state).to(device)
        done = torch.FloatTensor(np.float32(done)).unsqueeze(1).to(device)

        with torch.no_grad():
            # Target Policy Smoothing
            noise_h = (torch.randn_like(ah) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            noise_c = (torch.randn_like(ac) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            
            next_ah = (self.actor_H_target(next_state) + noise_h).clamp(0.0, 1.0)
            next_ac = (self.actor_C_target(next_state) + noise_c).clamp(0.0, 1.0)

            # --- Update Heater Critic ---
            target_Q1_H, target_Q2_H = self.critic_H_target(next_state, next_ah, next_ac)
            target_Q_H = torch.min(target_Q1_H, target_Q2_H)
            target_Q_H = rh + (1 - done) * self.gamma * target_Q_H

            # --- Update Cooler Critic ---
            target_Q1_C, target_Q2_C = self.critic_C_target(next_state, next_ah, next_ac)
            target_Q_C = torch.min(target_Q1_C, target_Q2_C)
            target_Q_C = rc + (1 - done) * self.gamma * target_Q_C

        # Optimize Heater Critic
        current_Q1_H, current_Q2_H = self.critic_H(state, ah, ac)
        critic_H_loss = F.mse_loss(current_Q1_H, target_Q_H) + F.mse_loss(current_Q2_H, target_Q_H)
        self.optimizer_critic_H.zero_grad()
        critic_H_loss.backward()
        self.optimizer_critic_H.step()
        
        # Optimize Cooler Critic
        current_Q1_C, current_Q2_C = self.critic_C(state, ah, ac)
        critic_C_loss = F.mse_loss(current_Q1_C, target_Q_C) + F.mse_loss(current_Q2_C, target_Q_C)
        self.optimizer_critic_C.zero_grad()
        critic_C_loss.backward()
        self.optimizer_critic_C.step()

        # Delayed policy updates
        if self.total_it % self.policy_freq == 0:
            
            # Update Heater Actor (Maximize its own centralized Critic Q1)
            actor_H_loss = -self.critic_H.Q1(state, self.actor_H(state), ac.detach()).mean()
            self.optimizer_H.zero_grad()
            actor_H_loss.backward()
            self.optimizer_H.step()
            
            # Update Cooler Actor (Maximize its own centralized Critic Q1)
            actor_C_loss = -self.critic_C.Q1(state, ah.detach(), self.actor_C(state)).mean()
            self.optimizer_C.zero_grad()
            actor_C_loss.backward()
            self.optimizer_C.step()

            # Soft update all targets
            for param, target_param in zip(self.critic_H.parameters(), self.critic_H_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            for param, target_param in zip(self.critic_C.parameters(), self.critic_C_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
                
            for param, target_param in zip(self.actor_H.parameters(), self.actor_H_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            for param, target_param in zip(self.actor_C.parameters(), self.actor_C_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)


def train():
    env = SurrogateMARLEnv(max_steps=MAX_STEPS)
    system = MATD3System(state_dim=8)
    
    print("\n--- Starting True MARL Training ---")
    print("Agent H: Conversion Optimization")
    print("Agent C: Thermal Physics Shielding\n")
    
    BEST_WEIGHTS_PATH = "matd3_best_weights.pth"
    
    best_mae = float('inf')
    episode_log = []
    
    for episode in range(1, EPISODES + 1):
        exploration_noise = max(0.05, 0.5 - (0.45 * (episode / 500.0)))
        
        state = env.reset()
        done = False
        steps = 0
        trace_data = []
        
        ep_H_reward = 0
        ep_C_reward = 0
        
        while not done:
            ideal_c = float(env.get_ideal_conversion(steps))
            actual_c = (0.7034 - state['M']) / 0.7034
            conv_err = ideal_c - actual_c
            time_frac = steps / float(MAX_STEPS)
            
            s_raw = np.array([float(state['Tr'])/100.0, float(state['Tj'])/100.0, float(state['I'])*500.0, float(state['M']), float(ideal_c), float(actual_c), float(conv_err), float(time_frac)], dtype=np.float32)
            
            # Decentralized Actors choose actions
            ah, ac = system.get_actions(s_raw, evaluate=False, current_noise=exploration_noise)
            
            # Combine for physics execution
            next_state, rewards, done, info = env.step([ah, ac])
            
            next_ideal_c = float(env.get_ideal_conversion(steps + 1))
            next_actual_c = (0.7034 - next_state['M']) / 0.7034
            next_conv_err = next_ideal_c - next_actual_c
            next_time_frac = (steps + 1) / float(MAX_STEPS)
            ns_raw = np.array([float(next_state['Tr'])/100.0, float(next_state['Tj'])/100.0, float(next_state['I'])*500.0, float(next_state['M']), float(next_ideal_c), float(next_actual_c), float(next_conv_err), float(next_time_frac)], dtype=np.float32)
            
            reward_h, reward_c = rewards
            
            system.memory.push(s_raw, ah, ac, reward_h, reward_c, ns_raw, done)
            if steps % 10 == 0:
                system.update()
            
            ep_H_reward += reward_h
            ep_C_reward += reward_c
            
            trace_data.append({
                'step': steps,
                'Tr': next_state['Tr'],
                'Tj': next_state['Tj'],
                'I': next_state['I'],
                'M': next_state['M'],
                'Fc': info['Fc'], 
                'Heater_mA': info['H'],
                'Raw_Fc': info['raw_Fc'],
                'Raw_Heater_mA': info['raw_H'],
                'Ideal_Conversion': info['ideal_conversion'],
                'Actual_Conversion': info['actual_conversion'],
                'Conv_Error': info['ideal_conversion'] - info['actual_conversion'],
                'Shield_Activated': 1 if info['shield_activated'] else 0
            })
            
            state = next_state
            steps += 1
            
        print(f"Episode {episode} | H-Rwd: {ep_H_reward:.2f} | C-Rwd: {ep_C_reward:.2f} | Steps: {steps}")
        
        df_trace = pd.DataFrame(trace_data)
        df_trace.to_csv("marl_trajectory.csv", index=False)
        
        # === EARLY TERMINATION PENALTY ===
        # If the episode ended before MAX_STEPS, the agents missed steps where
        # ideal conversion was high but actual was 0. Count every missed step
        # as 100% conversion error for a fair, unbiased MAE.
        steps_survived = steps
        missed_steps = MAX_STEPS - steps_survived
        if missed_steps > 0:
            # MAE over full episode horizon: survived errors + perfect-miss for skipped steps
            survived_error_sum = df_trace['Conv_Error'].abs().sum()
            # Avg ideal conversion for the missed portion (rough estimate: 0.5 for mid-run crashes)
            missed_ideal_avg = float(env.get_ideal_conversion(int(steps_survived + missed_steps / 2)))
            missed_error_sum = missed_steps * missed_ideal_avg
            mae = (survived_error_sum + missed_error_sum) / MAX_STEPS
        else:
            mae = df_trace['Conv_Error'].abs().mean()
        
        episode_log.append({
            'episode': episode,
            'mae': mae,
            'H_reward': ep_H_reward,
            'C_reward': ep_C_reward,
            'steps_survived': steps_survived
        })
        pd.DataFrame(episode_log).to_csv("marl_episode_metrics.csv", index=False)
        
        if mae < best_mae and steps >= MAX_STEPS - 1 and episode > 10:
            best_mae = mae
            df_trace.to_csv("optimal_marl_trajectory.csv", index=False)
            torch.save({
                'actor_H': system.actor_H.state_dict(),
                'actor_C': system.actor_C.state_dict(),
                'critic_H': system.critic_H.state_dict(),
                'critic_C': system.critic_C.state_dict()
            }, BEST_WEIGHTS_PATH)
            print(f"  -> New Best Optimal Trajectory Saved! (MAE: {mae:.5f})")

if __name__ == "__main__":
    train()
