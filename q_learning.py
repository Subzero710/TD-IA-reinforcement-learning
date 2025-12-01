import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import time

def update_q_table(Q, s, a, r, sprime, alpha, gamma):
    """
    Perform one Q-learning update for state-action pair (s, a).

    Q      : Q-table, shape [n_states, n_actions]
    s      : current state (int)
    a      : action taken (int)
    r      : reward received (float)
    sprime : next state (int)
    alpha  : learning rate in [0, 1]
    gamma  : discount factor in [0, 1]

    Returns the updated Q-table.
    """
    # Best future Q-value for next state
    best_next_q = np.max(Q[sprime])

    # Temporal Difference target
    td_target = r + gamma * best_next_q

    # TD error
    td_error = td_target - Q[s, a]

    # Q-learning update
    Q[s, a] = Q[s, a] + alpha * td_error

    return Q


def epsilon_greedy(Q, s, epsilone):
    """
    Epsilon-greedy action selection.

    Q        : Q-table, shape [n_states, n_actions]
    s        : current state (int)
    epsilone : epsilon in [0, 1] (exploration rate)

    Returns the selected action (int).
    """
    n_actions = Q.shape[1]

    # Exploration
    if np.random.rand() < epsilone:
        return np.random.randint(n_actions)

    # Exploitation (greedy action)
    return int(np.argmax(Q[s]))


if __name__ == "__main__":
    env = gym.make("Taxi-v3")
    env.reset()

    Q = np.zeros([env.observation_space.n, env.action_space.n])

    alpha = 0.3

    gamma = 0.95

    epsilon = 0.1 #exploration factor set to 10% here

    n_epochs = 5000
    max_itr_per_epoch = 200
    rewards = []

    for e in range(n_epochs):
        r = 0 #cumulative reward per epoch
        S, _ = env.reset()

        for _ in range(max_itr_per_epoch):
            A = epsilon_greedy(Q=Q, s=S, epsilone=epsilon)

            Sprime, R, done, truncated, info = env.step(A)

            r += R

            Q = update_q_table(
                Q=Q, s=S, a=A, r=R, sprime=Sprime, alpha=alpha, gamma=gamma
            )
            S = Sprime
            if done or truncated:
                break

        #print("episode #", e, " : r = ", r)

        rewards.append(r)

    print("Average reward = ", np.mean(rewards))


    plt.plot(rewards)
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.title("Q-learning on Taxi-v3")
    plt.show()


    print("Training finished.\n")


    n_test_episodes = 10
    epsilon_eval = 0.0
    
    print("Training finished.\n")

    # -------- Training result visualisation with GUI --------

    # close training env and create the GUI env
    env.close()
    env = gym.make("Taxi-v3", render_mode="human")

    for i in range(n_test_episodes):
        S, _ = env.reset()
        total_r = 0
        done = False
        truncated = False

        while not (done or truncated):
            env.render()
            A = epsilon_greedy(Q, S, epsilon_eval)
            Sprime, R, done, truncated, info = env.step(A)
            total_r += R
            S = Sprime
            time.sleep(0.2)

        print("Test episode", i, "reward =", total_r)

    env.close()


    env.close()