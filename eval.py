import numpy as np
import torch
from qango_env import Qango
from dqn_agent import DQNAgent
from network import QNetwork


def evaluate_agent(agent, env, n_episodes=100, device="cpu"):
    """
    Evaluate DQN Agent playing against random opponent (greedy, no exploration)
    
    Args:
        agent: DQNAgent instance
        env: Qango environment
        n_episodes: number of evaluation episodes
        device: torch device
    
    Returns:
        dict with win/loss/draw counts
    """
    agent.set_eval()
    wins = 0
    losses = 0
    draws = 0
    
    for episode in range(n_episodes):
        state = env.reset()
        done = False
        
        while not done:
            valid_actions = env.get_valid_actions()
            
            # Agent's turn (greedy)
            state_tensor = torch.tensor(state, dtype=torch.float32).to(device)
            action = agent.select_action(state_tensor, valid_actions, epsilon=0.0)
            
            next_state, reward, done, info = env.step(action)
            
            if done:
                if info["winner"] == 1:  # Agent won
                    wins += 1
                elif info["winner"] == -1:  # Agent lost
                    losses += 1
                else:  # Draw
                    draws += 1
                break
            
            # Random opponent's turn
            valid_actions = env.get_valid_actions()
            if valid_actions:
                opponent_action = np.random.choice(valid_actions)
                next_state, opp_reward, done, info = env.step(opponent_action)
                
                if done:
                    if info["winner"] == -1:  # Opponent won
                        losses += 1
                    elif info["winner"] == 1:  # This shouldn't happen (opponent is player -1)
                        wins += 1
                    else:  # Draw
                        draws += 1
            
            state = next_state
    
    agent.set_train()
    
    results = {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / n_episodes if n_episodes > 0 else 0
    }
    
    print(f"\n=== Evaluation over {n_episodes} episodes ===")
    print(f"Wins:     {wins}")
    print(f"Losses:   {losses}")
    print(f"Draws:    {draws}")
    print(f"Win Rate: {results['win_rate']:.2%}")
    
    return results


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = QNetwork(state_size=36, action_size=36, hidden_size=128)
    agent = DQNAgent(model=model, action_size=36, device=device)
    agent.load("checkpoints/best_model.pt")
    
    # Create environment
    env = Qango()
    
    # Evaluate (should be random performance ~33% win rate initially)
    evaluate_agent(agent, env, n_episodes=100, device=device)
    print(env.state)
