import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pandas as pd
import os
from torch.distributions import Normal
from scipy.optimize import minimize
from surrogate_env_direct import SurrogateConversionEnv

# Small model (64 units) + ODE Solver = Faster on high-freq CPU threads 
# (Avoids A100 PCIe overhead for tiny data transfers)
device = torch.device("cpu")
print("Optimization: Running on Xeon CPU to maximize simulator-model throughput.")

# Hyperparameters for TD3
HIDDEN_SIZE = 64
LR_ACTOR = 1e-4
LR_CRITIC = 1e-4
GAMMA = 0.99
TAU = 0.005
POLICY_NOISE = 0.2
NOISE_CLIP = 0.5
POLICY_FREQ = 2
EXPLORATION_NOISE = 0.1
WEIGHTS_PATH = "conversion_marl_weights.pth"
SAVE_INTERVAL = 10
EPISODES = 1000
CONVERGENCE_THRESHOLD = -500

class ReplayBuffer:
    def __init__(self, capacity=200000):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        batch = np.random.choice(len(self.buffer), batch_size, replace=False)
        state, action, reward, next_state, done = map(np.stack, zip(*[self.buffer[i] for i in batch]))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)

class TD3Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(TD3Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, HIDDEN_SIZE)
        self.fc2 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.action_head = nn.Linear(HIDDEN_SIZE, action_dim)

    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        # Deterministic output bounded [0, 1] using sigmoid
        action = torch.sigmoid(self.action_head(x))
        return action

class TD3Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(TD3Critic, self).__init__()
        
        # Q1 architecture
        self.fc1 = nn.Linear(state_dim + action_dim, HIDDEN_SIZE)
        self.fc2 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.q1_head = nn.Linear(HIDDEN_SIZE, 1)

        # Q2 architecture
        self.fc3 = nn.Linear(state_dim + action_dim, HIDDEN_SIZE)
        self.fc4 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.q2_head = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, state, action):
        sa = torch.cat([state, action], dim=1)
        
        q1 = torch.relu(self.fc1(sa))
        q1 = torch.relu(self.fc2(q1))
        q1 = self.q1_head(q1)
        
        q2 = torch.relu(self.fc3(sa))
        q2 = torch.relu(self.fc4(q2))
        q2 = self.q2_head(q2)
        
        return q1, q2

    def Q1(self, state, action):
        sa = torch.cat([state, action], dim=1)
        q1 = torch.relu(self.fc1(sa))
        q1 = torch.relu(self.fc2(q1))
        q1 = self.q1_head(q1)
        return q1

class TD3Agent:
    def __init__(self, state_dim, action_dim, name="Agent"):
        self.name = name
        self.gamma = GAMMA
        self.tau = TAU
        self.policy_noise = POLICY_NOISE
        self.noise_clip = NOISE_CLIP
        self.policy_freq = POLICY_FREQ
        self.total_it = 0
        
        self.actor = TD3Actor(state_dim, action_dim).to(device)
        self.actor_target = TD3Actor(state_dim, action_dim).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=LR_ACTOR)

        self.critic = TD3Critic(state_dim, action_dim).to(device)
        self.critic_target = TD3Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=LR_CRITIC)

        self.memory = ReplayBuffer()
        self.batch_size = 256

    def get_action(self, state, evaluate=False, current_noise=EXPLORATION_NOISE):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(state).cpu().numpy()[0]
        self.actor.train()
        
        if not evaluate:
            # Add clipped Gaussian noise for exploration, dynamically scaled
            noise = np.random.normal(0, current_noise, size=action.shape)
            action = (action + noise).clip(0.0, 1.0)
            
        return action

    def update(self):
        if len(self.memory) < self.batch_size:
            return

        self.total_it += 1

        state, action, reward, next_state, done = self.memory.sample(self.batch_size)

        state = torch.FloatTensor(state).to(device)
        action = torch.FloatTensor(action).to(device)
        reward = torch.FloatTensor(reward).unsqueeze(1).to(device)
        next_state = torch.FloatTensor(next_state).to(device)
        done = torch.FloatTensor(np.float32(done)).unsqueeze(1).to(device)

        with torch.no_grad():
            # Select action according to policy and add clipped noise (Target Policy Smoothing)
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(0.0, 1.0)

            # Compute the target Q value
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + (1 - done) * self.gamma * target_Q

        # Get current Q estimates
        current_Q1, current_Q2 = self.critic(state, action)

        # Compute critic loss
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        # Optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Delayed policy updates
        if self.total_it % self.policy_freq == 0:
            # Compute actor loss (Maximize Q1)
            actor_loss = -self.critic.Q1(state, self.actor(state)).mean()

            # Optimize the actor 
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # Soft update target networks
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)


def train():
    env = SurrogateConversionEnv(max_steps=7200) # 7200 steps * 0.5s = 3600s
    
    # Direct Control Agent: State = [Tr, Tj, I, M, ideal_conv, actual_conv, conv_err, time_frac]
    agent = TD3Agent(state_dim=8, action_dim=2, name="Agent")
    
    print("\n--- Model Architecture Note ---")
    print("Direct 2D Control TD3 Agent. Outputs Fc and H directly.")
    print("-------------------------------\n")
    best_mse = float('inf')
    OPTIMAL_WEIGHTS_PATH = "best_direct_marl_weights.pth"
    OPTIMAL_TRAJECTORY_PATH = "optimal_conversion_trajectory_direct.csv"
    EPISODE_METRICS_PATH = "episode_metrics_direct.csv"
    
    episode_log = []
    if os.path.exists(EPISODE_METRICS_PATH):
        try:
            old_log = pd.read_csv(EPISODE_METRICS_PATH)
            if not old_log.empty:
                if 'mse' in old_log.columns:
                    best_mse = old_log['mse'].min()
                elif 'avg_conv_error' in old_log.columns:
                    best_mse = (old_log['avg_conv_error']**2).min()
                print(f"Loaded baseline best MSE from metrics: {best_mse:.6f}")
        except Exception as e:
            print(f"Failed to load metrics: {e}")
    
    if os.path.exists(OPTIMAL_WEIGHTS_PATH):
        try:
            checkpoint = torch.load(OPTIMAL_WEIGHTS_PATH, map_location=device)
            agent.actor.load_state_dict(checkpoint['actor'])
            agent.critic.load_state_dict(checkpoint['critic'])
            print(f"Loaded optimal weights from {OPTIMAL_WEIGHTS_PATH}")
        except Exception as e:
            print(f"Failed to load optimal weights: {e}")
    elif os.path.exists(WEIGHTS_PATH):
        try:
            checkpoint = torch.load(WEIGHTS_PATH, map_location=device)
            agent.actor.load_state_dict(checkpoint['actor'])
            agent.critic.load_state_dict(checkpoint['critic'])
            print(f"Loaded existing weights from {WEIGHTS_PATH}")
        except Exception as e:
            print(f"Failed to load weights: {e}")
            
    print("Starting Hierarchical MARL Training...")
    
    import datetime
    run_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_folder = f"run_data_{run_timestamp}"
    os.makedirs(run_folder, exist_ok=True)
    print(f"Saving episode data to folder: {run_folder}")
    
    for episode in range(1, EPISODES + 1):
        # Annealed Exploration Noise: Start at 0.5 (massive random search) and decay to 0.05
        # The flatlining means 0.1 static noise was never enough to push the agent out of 0.0 boundary.
        exploration_noise = max(0.05, 0.5 - (0.45 * (episode / 500.0)))
        
        state = env.reset()
        done = False
        steps = 0
        trace_data = []
        
        # Load optimal trajectory for guidance if it exists
        opt_actions = None
        if os.path.exists(OPTIMAL_TRAJECTORY_PATH):
            try:
                opt_df = pd.read_csv(OPTIMAL_TRAJECTORY_PATH)
                if 'Fc' in opt_df.columns and 'Heater_mA' in opt_df.columns:
                    # Normalize back to [0, 1] for blending
                    opt_fc_norm = opt_df['Fc'].values / 0.75
                    opt_h_norm = (opt_df['Heater_mA'].values - 4.0) / 16.0
                    opt_actions = np.column_stack((opt_fc_norm, opt_h_norm))
            except:
                pass
        
        ep_conv_reward = 0
        ep_track_reward = 0
        
        prev_t_ref = state['Tr'] # Start T_ref at current reactor temp
        prev_fc = 0.0
        prev_h = 4.0
        
        while not done:
            ideal_c = env.get_ideal_conversion(steps)
            actual_c = (0.7034 - state['M']) / 0.7034
            conv_err = ideal_c - actual_c
            time_frac = steps / 7200.0
            
            # 1. Direct Control Agent Action (State expansion adds time/target/error context)
            s_raw = np.array([state['Tr']/100.0, state['Tj']/100.0, state['I']*500.0, state['M'], ideal_c, actual_c, conv_err, time_frac], dtype=np.float32)
            
            # Using evaluate=False to include exploration noise during training
            action_raw = agent.get_action(s_raw, evaluate=False, current_noise=exploration_noise)
            
            # Apply Trajectory Guidance: Blend model action with optimal actuator values if available
            guidance_alpha = 0.6 if opt_actions is not None else 0.0 # 60% lock onto best known path
            
            if opt_actions is not None and steps < len(opt_actions):
                opt_a = opt_actions[steps]
                final_action = (1.0 - guidance_alpha) * action_raw + guidance_alpha * opt_a
            else:
                final_action = action_raw
                
            # Map action back to physical actuator ranges
            # fc: [0, 0.75]
            # h: [4.0, 20.0]
            final_action = np.clip(final_action, 0.0, 1.0)
            fc_val = final_action[0] * 0.75
            h_val = 4.0 + (final_action[1] * 16.0)
            
            # 2. Environment Step
            acts = {'Fc': fc_val, 'H': h_val}
            next_state, rewards, done, info = env.step(acts)
            
            prev_fc, prev_h = fc_val, h_val
            
            next_ideal_c = env.get_ideal_conversion(steps + 1)
            next_actual_c = (0.7034 - next_state['M']) / 0.7034
            next_conv_err = next_ideal_c - next_actual_c
            next_time_frac = (steps + 1) / 7200.0
            ns_raw = np.array([next_state['Tr']/100.0, next_state['Tj']/100.0, next_state['I']*500.0, next_state['M'], next_ideal_c, next_actual_c, next_conv_err, next_time_frac], dtype=np.float32)
            # Apply Tether Penalty (Discourage drifting from known optimal path)
            tether_penalty = 0.0
            if opt_actions is not None and steps < len(opt_actions):
                tether_penalty = -50.0 * np.sum((final_action - opt_actions[steps])**2)
                
            total_conv_reward = rewards['conversion'] + tether_penalty
            
            # 3. Store memory and train every 10 steps
            agent.memory.push(s_raw, final_action, total_conv_reward, ns_raw, done)
            if steps % 10 == 0:
                agent.update()
            
            ep_conv_reward += total_conv_reward
            ep_track_reward += rewards['tracker']
            
            trace_data.append({
                'step': steps,
                'Tr': next_state['Tr'],
                'Tj': next_state['Tj'],
                'I': next_state['I'],
                'M': next_state['M'],
                'T_ref': 45.0, # Dummy for dashboard compatibility
                'Fc': info.get('Fc', fc_val),           # Safe Shielded Action
                'Heater_mA': info.get('H', h_val),      # Safe Shielded Action
                'Raw_Fc': info.get('raw_Fc', fc_val),   # Agent Network Output
                'Raw_Heater_mA': info.get('raw_H', h_val), # Agent Network Output
                'Ideal_Conversion': info['ideal_conversion'],
                'Actual_Conversion': info['actual_conversion'],
                'Conv_Error': info['ideal_conversion'] - info['actual_conversion']
            })
            
            state = next_state
            steps += 1
        
        print(f"Episode {episode} | ConvR: {ep_conv_reward:.2f} | TrackR: {ep_track_reward:.2f}")
        
        # Save output for dashboard visualization
        df_trace = pd.DataFrame(trace_data)
        df_trace.to_csv("conversion_trajectory_direct.csv", index=False)
        
        # Save episode trace data into the timestamped run folder for animation/analysis
        df_trace.to_csv(os.path.join(run_folder, f"episode_{episode}.csv"), index=False)
        
        # Calculate Episode-level Metrics
        mae = df_trace['Conv_Error'].abs().mean()
        mse = (df_trace['Conv_Error']**2).mean()
        episode_log.append({
            'episode': episode,
            'mae': mae,
            'mse': mse,
            'total_conv_reward': ep_conv_reward,
            'total_track_reward': ep_track_reward
        })
        pd.DataFrame(episode_log).to_csv(EPISODE_METRICS_PATH, index=False)
        
        # Save optimal run if this is the best one so far (minimizing tracking error via MSE)
        if mse < best_mse:
            best_mse = mse
            df_trace.to_csv(OPTIMAL_TRAJECTORY_PATH, index=False)
            torch.save({
                'actor': agent.actor.state_dict(),
                'critic': agent.critic.state_dict(),
            }, OPTIMAL_WEIGHTS_PATH)
            print(f"--> New Best Episode! MSE: {mse:.6f} | MAE: {mae*100:.4f}%. Saved to {OPTIMAL_TRAJECTORY_PATH}")
            
        if episode % SAVE_INTERVAL == 0:
            torch.save({
                'actor': agent.actor.state_dict(),
                'critic': agent.critic.state_dict(),
            }, WEIGHTS_PATH)
            
        # Check for convergence
        if episode > 10 and ep_track_reward > CONVERGENCE_THRESHOLD:
            if episode >= 50:
                print("Good convergence detected! Continuing training to guarantee stability over 1000 episodes.")

if __name__ == "__main__":
    train()
