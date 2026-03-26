# train.py
import os
import random
import numpy as np
import torch

from qango_env import Qango
from dqn_agent import DQNAgent
from network import QNetwork


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_vs_random(agent, n_episodes=50, device="cpu"):
    """
    Quick evaluation: Agent (player 1) vs random opponent (player -1).
    Returns dict with wins/losses/draws.
    """
    env = Qango(seed=123)
    agent.set_eval()

    wins, losses, draws = 0, 0, 0

    for _ in range(n_episodes):
        state = env.reset()
        done = False

        while not done:
            # Agent turn
            valid_actions = env.get_valid_actions()
            state_tensor = torch.tensor(state, dtype=torch.float32, device=device)
            action = agent.select_action(state_tensor, valid_actions, epsilon=0.0)
            next_state, reward, done, info = env.step(action)

            if done:
                winner = info["winner"]
                if winner == 1:
                    wins += 1
                elif winner == -1:
                    losses += 1
                else:
                    draws += 1
                break

            # Random opponent turn
            valid_actions = env.get_valid_actions()
            opp_action = random.choice(valid_actions)
            next_state, opp_reward, done, info = env.step(opp_action)

            if done:
                winner = info["winner"]
                if winner == 1:
                    wins += 1
                elif winner == -1:
                    losses += 1
                else:
                    draws += 1

            state = next_state

    agent.set_train()
    return {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / n_episodes if n_episodes else 0.0
    }

def board_score(env):
    return env.count_open_fours(1) - env.count_open_fours(-1)

def train_dqn(
    train_episodes=5000,
    max_steps_per_episode=32,
    batch_size=32,
    gamma=0.99,
    lr=1e-4,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay=0.9999,
    target_update_every=500,
    eval_every=500,
    eval_episodes=100,
    save_dir="checkpoints",
    seed=42,
):
    set_seed(seed)
    os.makedirs(save_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = Qango(seed=seed)

    model = QNetwork(state_size=36, action_size=36)
    agent = DQNAgent(model=model, action_size=36, lr=lr, device=device)

    epsilon = epsilon_start
    global_step = 0
    best_win_rate = -1.0

    print(f"Training on device: {device}")
    print(f"Train episodes: {train_episodes}")

    for episode in range(1, train_episodes + 1):
        state = env.reset()
        done = False
        episode_reward = 0.0
        losses = []

        for _ in range(max_steps_per_episode):
            score_before = board_score(env)
            # Agent turn
            valid_actions = env.get_valid_actions()
            state_tensor = torch.tensor(state, dtype=torch.float32, device=device)
            action = agent.select_action(state_tensor, valid_actions, epsilon=epsilon)

            next_state, reward, done, info = env.step(action)

            # If not done, random opponent plays
            if not done:
                opp_valid_actions = env.get_valid_actions()
                opp_action = random.choice(opp_valid_actions)
                next_state_after_opp, opp_reward, done, info = env.step(opp_action)

                # Reward shaping from agent perspective:
                # if opponent wins now -> negative reward
                if done and info["winner"] == -1:
                    reward = -1.0
                next_state = next_state_after_opp
            
            score_after = board_score(env)
            next_valid_mask = np.zeros(36, dtype=bool)
            if not done:
                next_valid_mask[env.get_valid_actions()] = True 
                alpha = .1
                reward += float(np.clip((alpha * (score_after - score_before)), -1.0, 1.0))

            # Store transition and train
            agent.remember(state, action, next_valid_mask, reward, next_state, done)
            loss = agent.train_step(batch_size=batch_size, gamma=gamma)
            if loss is not None:
                losses.append(loss)

            state = next_state
            episode_reward += reward
            global_step += 1

            # target net update
            if global_step % target_update_every == 0:
                agent.update_target_network()

            if done:
                break

        # epsilon decay
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

        # if episode % 100 == 0:
        #     avg_loss = float(np.mean(losses)) if losses else 0.0
        #     print(
        #         f"Episode {episode:5d}/{train_episodes} | "
        #         f"reward={episode_reward:6.2f} | "
        #         f"avg_loss={avg_loss:8.5f} | "
        #         f"epsilon={epsilon:6.4f}"
        #     )

        # periodic eval
        if episode % eval_every == 0:
            results = evaluate_vs_random(agent, n_episodes=eval_episodes, device=device)
            print(
                f"[Eval] ep={episode} | "
                f"W={results['wins']} L={results['losses']} D={results['draws']} | "
                f"win_rate={results['win_rate']:.2%}"
            )

            # save best
            if results["win_rate"] > best_win_rate:
                best_win_rate = results["win_rate"]
                best_path = os.path.join(save_dir, "best_model.pt")
                agent.save(best_path)
                print(f"New best model saved: {best_path}")
    final_path = os.path.join(save_dir, "last_model.pt")
    agent.save(final_path)
    print(f"Final model saved: {final_path}")


if __name__ == "__main__":
    train_dqn(
        train_episodes=50000,
        eval_every=500,
        eval_episodes=100,
    )