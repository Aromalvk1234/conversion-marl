import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from marl_trainer import TD3Actor

device = torch.device("cpu")

def test_pretrained_agent():
    print("Loading Pretrained Weights...")
    actor = TD3Actor(state_dim=8, action_dim=1).to(device)
    try:
        checkpoint = torch.load("best_conversion_marl_weights.pth", map_location=device)
        actor.load_state_dict(checkpoint['conversion_actor'])
        print("Weights loaded successfully.")
    except Exception as e:
        print(f"Failed to load weights: {e}")
        return

    print("Loading Optimal Trajectory...")
    opt_df = pd.read_csv("optimal_conversion_trajectory.csv")

    predictions = []
    actual_trefs = []

    actor.eval()
    with torch.no_grad():
        for index, row in opt_df.iterrows():
            # Extract state exactly as in pretrain_agent.py and marl_trainer.py
            tr = row['Tr'] / 100.0
            tj = row['Tj'] / 100.0
            i_val = row['I'] * 500.0
            m_val = row['M']
            ideal_c = row['Ideal_Conversion']
            actual_c = row['Actual_Conversion']
            conv_err = row['Conv_Error']
            time_frac = row['step'] / 7200.0

            state = [tr, tj, i_val, m_val, ideal_c, actual_c, conv_err, time_frac]
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)

            # Get predicted action [0, 1]
            pred_action = actor(state_tensor).numpy()[0][0]
            
            # Inverse map back to T_ref
            pred_t_ref = 45.0 + pred_action * 30.0
            
            predictions.append(pred_t_ref)
            actual_trefs.append(row['T_ref'])

    plt.figure(figsize=(10, 5))
    plt.plot(actual_trefs, label='Optimal CSV T_ref', linestyle='--')
    plt.plot(predictions, label='Pre-trained Agent T_ref Output')
    plt.legend()
    plt.title("Pre-Trained Agent Output Verification")
    plt.savefig("pretrained_verification.png")
    print("Saved plot to pretrained_verification.png")

if __name__ == "__main__":
    test_pretrained_agent()
