import numpy as np
import tensorflow as tf
import pandas as pd

# Try to import gymnasium first, fallback to gym if not available
try:
    import gymnasium as gym
    GYMNASIUM_AVAILABLE = True
except ImportError:
    import gym
    GYMNASIUM_AVAILABLE = False

# Suppress TensorFlow warnings
tf.get_logger().setLevel('ERROR')

OUTPUT_GRAPH = True
MAX_EPISODE = 500
DISPLAY_REWARD_THRESHOLD = 200  # renders environment if total episode reward is greater then this threshold
MAX_EP_STEPS = 2000   # maximum time step in one episode
RENDER = False  # rendering wastes time
GAMMA = 0.9     # reward discount in TD error
LR_A = 0.001    # learning rate for actor
LR_C = 0.01     # learning rate for critic

class Actor(tf.keras.Model):
    def __init__(self, n_features, n_actions, lr=0.001):
        super(Actor, self).__init__()
        self.n_actions = n_actions
        
        # Define layers using Keras
        self.l1 = tf.keras.layers.Dense(
            units=20,
            activation=tf.nn.relu,
            kernel_initializer=tf.random_normal_initializer(0., .1),
            bias_initializer=tf.constant_initializer(0.1),
            name='l1'
        )
        
        self.acts_prob = tf.keras.layers.Dense(
            units=n_actions,
            activation=tf.nn.softmax,
            kernel_initializer=tf.random_normal_initializer(0., .1),
            bias_initializer=tf.constant_initializer(0.1),
            name='acts_prob'
        )
        
        # Optimizer
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    def call(self, state):
        # Ensure input has the right shape (batch_size, features)
        if len(state.shape) == 1:
            state = tf.expand_dims(state, axis=0)
        x = self.l1(state)
        return self.acts_prob(x)

    def choose_action(self, s):
        s = tf.convert_to_tensor(s, dtype=tf.float32)
        if len(s.shape) == 1:
            s = tf.expand_dims(s, axis=0)
        probs = self(s)  # get probabilities for all actions
        return np.random.choice(np.arange(probs.shape[1]), p=probs.numpy().ravel())   # return a int

    @tf.function
    def learn(self, s, a, td):
        # Ensure proper shape
        if len(s.shape) == 1:
            s = tf.expand_dims(s, axis=0)
            
        with tf.GradientTape() as tape:
            # Forward pass
            acts_prob = self(s)
            # Calculate loss
            log_prob = tf.math.log(acts_prob[0, a])
            exp_v = tf.reduce_mean(log_prob * td)  # advantage (TD_error) guided loss
            loss = -exp_v  # We want to maximize exp_v, so minimize -exp_v
            
        # Compute gradients
        gradients = tape.gradient(loss, self.trainable_variables)
        # Apply gradients
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        
        return exp_v


class Critic(tf.keras.Model):
    def __init__(self, n_features, lr=0.01):
        super(Critic, self).__init__()
        
        # Define layers using Keras
        self.l1 = tf.keras.layers.Dense(
            units=20,
            activation=tf.nn.relu,
            kernel_initializer=tf.random_normal_initializer(0., .1),
            bias_initializer=tf.constant_initializer(0.1),
            name='l1'
        )
        
        self.v = tf.keras.layers.Dense(
            units=1,
            activation=None,
            kernel_initializer=tf.random_normal_initializer(0., .1),
            bias_initializer=tf.constant_initializer(0.1),
            name='V'
        )
        
        # Optimizer
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    def call(self, state):
        # Ensure input has the right shape (batch_size, features)
        if len(state.shape) == 1:
            state = tf.expand_dims(state, axis=0)
        x = self.l1(state)
        return self.v(x)

    @tf.function
    def learn(self, s, r, s_):
        # Ensure proper shapes
        if len(s.shape) == 1:
            s = tf.expand_dims(s, axis=0)
        if len(s_.shape) == 1:
            s_ = tf.expand_dims(s_, axis=0)
            
        with tf.GradientTape() as tape:
            # Forward pass
            v = self(s)
            v_ = self(s_)
            
            # Calculate TD error
            td_error = r + GAMMA * v_ - v
            loss = tf.square(td_error)  # TD_error = (r+gamma*V_next) - V_eval
            
        # Compute gradients
        gradients = tape.gradient(loss, self.trainable_variables)
        # Apply gradients
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        
        return td_error[0, 0]


# Create environment
if GYMNASIUM_AVAILABLE:
    env = gym.make('CartPole-v1')  # Using v1 instead of v0
else:
    env = gym.make('CartPole-v1')  # Using v1 instead of v0

# Handle seeding differently based on gym version
if GYMNASIUM_AVAILABLE:
    env.reset(seed=1)  # reproducible
else:
    env.seed(1)  # reproducible for older gym
    env.reset()

N_F = env.observation_space.shape[0]
N_A = env.action_space.n

# Create actor and critic networks
actor = Actor(n_features=N_F, n_actions=N_A, lr=LR_A)
critic = Critic(n_features=N_F, lr=LR_C)

# Build the models by calling them once
dummy_state = tf.convert_to_tensor(np.random.random(N_F), dtype=tf.float32)
_ = actor(dummy_state)
_ = critic(dummy_state)

res = []
for i_episode in range(MAX_EPISODE):
    # Handle reset differently based on gym version
    if GYMNASIUM_AVAILABLE:
        s, _ = env.reset()  # In gymnasium, reset returns (observation, info)
    else:
        s = env.reset()  # In older gym, reset returns only observation
    
    t = 0
    track_r = []
    while True:
        if RENDER: 
            env.render()

        a = actor.choose_action(s)

        # Handle step differently based on gym version
        if GYMNASIUM_AVAILABLE:
            # gymnasium version
            s_, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated
        else:
            # older gym version
            step_result = env.step(a)
            if len(step_result) == 4:
                s_, r, done, info = step_result
                terminated = done
                truncated = False
            else:
                s_, r, terminated, truncated, info = step_result
                done = terminated or truncated

        if done: 
            r = -20

        track_r.append(r)

        # Learn
        td_error = critic.learn(s, r, s_)  # gradient = grad[r + gamma * V(s_) - V(s)]
        actor.learn(s, a, td_error)     # true_gradient = grad[logPi(s,a) * td_error]

        s = s_
        t += 1

        if done or t >= MAX_EP_STEPS:
            ep_rs_sum = sum(track_r)

            if 'running_reward' not in globals():
                running_reward = ep_rs_sum
            else:
                running_reward = running_reward * 0.95 + ep_rs_sum * 0.05
            if running_reward > DISPLAY_REWARD_THRESHOLD: 
                RENDER = True  # rendering
            print("episode:", i_episode, "  reward:", int(running_reward))
            res.append([i_episode, running_reward])
            break

pd.DataFrame(res, columns=['episode', 'a2c_reward']).to_csv('../a2c_reward.csv')
print("Training completed and results saved to ../a2c_reward.csv")