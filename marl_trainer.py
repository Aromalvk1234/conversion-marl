import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pandas as pd
import os
from torch.distributions import Normal
from scipy.optimize import minimize
from surrogate_env import SurrogateConversionEnv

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

    def get_action(self, state, evaluate=False):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(state).cpu().numpy()[0]
        self.actor.train()
        
        if not evaluate:
            # Add clipped Gaussian noise for exploration
            noise = np.random.normal(0, EXPLORATION_NOISE, size=action.shape)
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


class NMPCTracker:
    def __init__(self, env):
        self.env = env
        # Higher resolution control grid
        self.u_grid = [
            (fc, h) for fc in np.linspace(0.01, 0.75, 6) 
                    for h in np.linspace(4.0, 20.0, 6)
        ]
        
    def get_action(self, state, t_ref, prev_fc, prev_h):
        best_u = (0.05, 4.0)
        best_cost = float('inf')
        
        # N-step ahead prediction
        for fc, h in self.u_grid:
            y0 = [state['Tr'], state['Tj'], state['I'], state['M']]
            
            dt_sim = 0.5
            cost = 0.0
            
            # Penalize harsh changes in control action
            du_cost = 5.0 * (fc - prev_fc)**2 + 0.5 * (h - prev_h)**2
            
            # Predict 5 seconds into the future (10 steps)
            for step in range(10):
                d_vars = self.env._kinetics_and_energy_ode(0, y0, fc, h)
                y0[0] += d_vars[0] * dt_sim
                y0[1] += d_vars[1] * dt_sim
                y0[2] += d_vars[2] * dt_sim
                y0[3] += d_vars[3] * dt_sim
                
                # Sum tracking error across the entire horizon
                cost += (y0[0] - t_ref)**2
                
            total_cost = cost + du_cost
            
            if total_cost < best_cost:
                best_cost = total_cost
                best_u = (fc, h)
                
        return best_u

def train():
    env = SurrogateConversionEnv(max_steps=7200) # 7200 steps * 0.5s = 3600s
    
    # Conversion Agent: State = [Tr, Tj, I, M, ideal_conv, actual_conv, conv_err, time_frac] 
    conv_agent = TD3Agent(state_dim=8, action_dim=1, name="Conversion")
    
    # NMPC Tracker runs greedily using Nonlinear Model Predictive Control equations.
    # It dynamically calculates the best actuator moves (Fc, Heater) by predicting the future
    # states of the ODEs in real-time at every step. Because of this exact forward-prediction, 
    # the tracker uses ZERO neural networks and learns NO parametric weights! 
    # Therefore, there is only ONE model file (for the conversion agent), not two.
    # We print a reminder of this architecture to the console.
    print("\n--- Model Architecture Note ---")
    print("Why is there only 1 .pth file?")
    print("1. Conversion Agent (Actor/Critic) is a Neural Network -> Saves to .pth")
    print("2. Tracker Agent (NMPC) uses real-time Calculus/ODE solvers -> No Neural Net -> No weights to save!")
    print("-------------------------------\n")
    track_agent = NMPCTracker(env)
    best_mse = float('inf')
    OPTIMAL_WEIGHTS_PATH = "best_conversion_marl_weights.pth"
    OPTIMAL_TRAJECTORY_PATH = "optimal_conversion_trajectory.csv"
    EPISODE_METRICS_PATH = "episode_metrics.csv"
    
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
            conv_agent.actor.load_state_dict(checkpoint['conversion_actor'])
            conv_agent.critic.load_state_dict(checkpoint['conversion_critic'])
            print(f"Loaded optimal weights from {OPTIMAL_WEIGHTS_PATH}")
        except Exception as e:
            print(f"Failed to load optimal weights: {e}")
    elif os.path.exists(WEIGHTS_PATH):
        try:
            checkpoint = torch.load(WEIGHTS_PATH, map_location=device)
            conv_agent.actor.load_state_dict(checkpoint['conversion_actor'])
            conv_agent.critic.load_state_dict(checkpoint['conversion_critic'])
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
        state = env.reset()
        done = False
        steps = 0
        trace_data = []
        
        # Load optimal trajectory for guidance if it exists
        opt_t_refs = None
        if os.path.exists(OPTIMAL_TRAJECTORY_PATH):
            try:
                opt_df = pd.read_csv(OPTIMAL_TRAJECTORY_PATH)
                if 'T_ref' in opt_df.columns:
                    opt_t_refs = opt_df['T_ref'].values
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
            
            # 1. Conversion Agent Action (State expansion adds time/target/error context)
            s_raw = np.array([state['Tr']/100.0, state['Tj']/100.0, state['I']*500.0, state['M'], ideal_c, actual_c, conv_err, time_frac], dtype=np.float32)
            
            # Using evaluate=False to include exploration noise during training
            action_c_raw = conv_agent.get_action(s_raw, evaluate=False)
            
            # Apply Trajectory Guidance: Blend model action with optimal setpoint if available
            guidance_alpha = 0.6 if opt_t_refs is not None else 0.0 # Increased guidance for tighter tracking
            
            if opt_t_refs is not None and steps < len(opt_t_refs):
                opt_val_norm = (opt_t_refs[steps] - 45.0) / 30.0
                final_action = (1.0 - guidance_alpha) * action_c_raw + guidance_alpha * np.array([opt_val_norm])
            else:
                final_action = action_c_raw

            final_action = np.clip(final_action, 0.0, 1.0)
            
            # Map [0,1] to [45, 75] as per physical trial requirements
            t_ref_target = 45.0 + final_action[0] * 30.0
            
            # Proportional direct scaling based on error to force aggressive tracking
            t_ref_target += (conv_err * 20.0) # Push setpoint directly up if we are lagging behind ideal conversion
            
            # Safety Constraint: Sigmoidal Thermal Envelope
            # Binds the physical maximum allowed temperature exactly to the ideal S-Curve
            # +5.0C buffer gives the agent breathing room to correct small lags without allowing massive 55C spikes at Step 100.
            safe_max_temp = 45.0 + (ideal_c * 30.0) + 5.0
            safe_max_temp = np.min([safe_max_temp, 75.0])
            t_ref_target = np.clip(t_ref_target, 45.0, safe_max_temp)
            
            # Rate limit T_ref change (Increased to 0.2C/sec for more responsive tracking)
            t_ref = prev_t_ref + np.clip(t_ref_target - prev_t_ref, -0.2, 0.2)
            # Bound t_ref to [45, 75]
            t_ref = np.clip(t_ref, 45.0, 75.0)
            prev_t_ref = t_ref
            
            # 2. Tracker NMPC Action
            fc_val, h_val = track_agent.get_action(state, t_ref, prev_fc, prev_h)
            
            # 3. Environment Step
            acts = {'Fc': fc_val, 'H': h_val}
            next_state, rewards, done, info = env.step(t_ref, acts)
            
            prev_fc, prev_h = fc_val, h_val
            
            next_ideal_c = env.get_ideal_conversion(steps + 1)
            next_actual_c = (0.7034 - next_state['M']) / 0.7034
            next_conv_err = next_ideal_c - next_actual_c
            next_time_frac = (steps + 1) / 7200.0
            ns_raw = np.array([next_state['Tr']/100.0, next_state['Tj']/100.0, next_state['I']*500.0, next_state['M'], next_ideal_c, next_actual_c, next_conv_err, next_time_frac], dtype=np.float32)
            
            # 4. Store memory and train every 10 steps
            conv_agent.memory.push(s_raw, final_action, rewards['conversion'], ns_raw, done)
            if steps % 10 == 0:
                conv_agent.update()
            
            ep_conv_reward += rewards['conversion']
            ep_track_reward += rewards['tracker']
            
            trace_data.append({
                'step': steps,
                'Tr': next_state['Tr'],
                'Tj': next_state['Tj'],
                'I': next_state['I'],
                'M': next_state['M'],
                'T_ref': t_ref,
                'Fc': fc_val,
                'Heater_mA': h_val,
                'Ideal_Conversion': info['ideal_conversion'],
                'Actual_Conversion': info['actual_conversion'],
                'Conv_Error': info['ideal_conversion'] - info['actual_conversion']
            })
            
            state = next_state
            steps += 1
        
        print(f"Episode {episode} | ConvR: {ep_conv_reward:.2f} | TrackR: {ep_track_reward:.2f}")
        
        # Save output for dashboard visualization
        df_trace = pd.DataFrame(trace_data)
        df_trace.to_csv("conversion_trajectory.csv", index=False)
        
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
                'conversion_actor': conv_agent.actor.state_dict(),
                'conversion_critic': conv_agent.critic.state_dict(),
                'tracker': {}
            }, OPTIMAL_WEIGHTS_PATH)
            print(f"--> New Best Episode! MSE: {mse:.6f} | MAE: {mae*100:.4f}%. Saved to {OPTIMAL_TRAJECTORY_PATH}")
            
        if episode % SAVE_INTERVAL == 0:
            torch.save({
                'conversion_actor': conv_agent.actor.state_dict(),
                'conversion_critic': conv_agent.critic.state_dict(),
                'tracker': {}
            }, WEIGHTS_PATH)
            
        # Check for convergence
        if episode > 10 and ep_track_reward > CONVERGENCE_THRESHOLD:
            if episode >= 50:
                print("Good convergence detected! Continuing training to guarantee stability over 1000 episodes.")

if __name__ == "__main__":
    train()
