from abalone.ai.neural_network import AbaloneNet
from abalone.ai.replay_buffer import ReplayBuffer
from abalone.ai.self_play import self_play_game
from abalone.ai.train_alphago import train_alphago_style

import torch

model = AbaloneNet()
replay_buffer = ReplayBuffer(capacity=10000)

N_GAMES = 100  # total self-play games to generate
EPOCHS_PER_TRAIN = 5

for i in range(N_GAMES):
    print(f"\n🎮 Self-play game {i+1}/{N_GAMES}")
    winner = self_play_game(model, replay_buffer, max_depth=2)

    if (i + 1) % 10 == 0:  # every 10 games, train
        print(f"\n📚 Training on {len(replay_buffer)} samples...")
        model, history = train_model(model, replay_buffer, epochs=EPOCHS_PER_TRAIN)
        torch.save(model.state_dict(), f"models/model_after_game_{i+1}.pt")
