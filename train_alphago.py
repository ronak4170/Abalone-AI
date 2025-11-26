from abalone.ai.neural_network import AbaloneNet
from abalone.ai.replay_buffer import ReplayBuffer
from abalone.ai.self_play import self_play_game
from abalone.ai.trainer import AbaloneTrainer


def train_alphago_style(num_games=100, epochs_per_iteration=10, max_depth=2):
    model = AbaloneNet()
    trainer = AbaloneTrainer(model)
    
    for iteration in range(num_games):
        print(f"Self-play game {iteration + 1}")
        winner = self_play_game(model, trainer.replay_buffer, max_depth=max_depth)
        print(f"Winner: {'White' if winner else 'Black'}")
        
        # Train after each game
        if len(trainer.replay_buffer) >= 64:  # minimum batch size
            trainer.train(epochs=epochs_per_iteration)
            
    return model

if __name__ == "__main__":
    trained_model = train_alphago_style()
    # Save the model if needed
    torch.save(trained_model.state_dict(), "trained_abalone_model.pth")