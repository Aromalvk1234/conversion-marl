import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import os

from marl_trainer import TD3Actor, TD3Critic

device = torch.device("cpu")

def main():
    csv_path = "optimal_conversion_trajectory.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    print(f"Loading optimal trajectory from {csv_path}...")
    df = pd.read_csv(csv_path)

    states = []
    targets = []

    # Parse dataset into State -> Action mapping mimicking the exact normalizations in marl_trainer.py
    for index, row in df.iterrows():
        # State Vector
        tr = row['Tr'] / 100.0
        tj = row['Tj'] / 100.0
        i_val = row['I'] * 500.0
        m_val = row['M']
        ideal_c = row['Ideal_Conversion']
        actual_c = row['Actual_Conversion']
        conv_err = row['Conv_Error']
        time_frac = row['step'] / 7200.0

        state = [tr, tj, i_val, m_val, ideal_c, actual_c, conv_err, time_frac]
        
        # Target Action (Reversing the mapping: T_ref = 45.0 + action * 30.0)
        t_ref = row['T_ref']
        # Squeeze the target action mapping slightly so we don't force a sigmoid to output exactly 0.0 or 1.0
        # which causes vanishing gradients in MSE during Behavioral Cloning.
        target_action = (t_ref - 45.0) / 30.0 
        target_action = np.clip(target_action, 0.05, 0.95)

        states.append(state)
        targets.append([target_action])

    X = torch.FloatTensor(np.array(states)).to(device)
    Y = torch.FloatTensor(np.array(targets)).to(device)

    print(f"Dataset shape: X={X.shape}, Y={Y.shape}")

    # Initialize Actor
    actor = TD3Actor(state_dim=8, action_dim=1).to(device)
    optimizer = optim.Adam(actor.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    epochs = 200
    batch_size = 256

    print("Starting Behavioral Cloning (Supervised Learning)...")
    dataset_size = len(X)
    
    for epoch in range(epochs):
        permutation = torch.randperm(dataset_size)
        epoch_loss = 0.0
        batches = 0
        
        for i in range(0, dataset_size, batch_size):
            indices = permutation[i:i+batch_size]
            batch_x, batch_y = X[indices], Y[indices]
            
            optimizer.zero_grad()
            preds = actor(batch_x)
            loss = loss_fn(preds, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            batches += 1
            
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}/{epochs} - MSE Loss: {epoch_loss/batches:.6f}")

    # Save to standard weights path so marl_trainer.py picks it up automatically
    save_path = "conversion_marl_weights.pth"
    best_save_path = "best_conversion_marl_weights.pth"
    
    # Initialize a dummy critic so marl_trainer.py doesn't crash on load_state_dict
    dummy_critic = TD3Critic(state_dim=8, action_dim=1).to(device)
    
    checkpoint = {
        'conversion_actor': actor.state_dict(),
        'conversion_critic': dummy_critic.state_dict(),
        'tracker': {}
    }
    
    torch.save(checkpoint, save_path)
    torch.save(checkpoint, best_save_path)
    
    print(f"Successfully saved pre-trained weights to {save_path} and {best_save_path}")
    print("You can now run 'python marl_trainer.py' which will load these weights as a perfect baseline!")

if __name__ == "__main__":
    main()
