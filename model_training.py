import pickle
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import torch.nn as nn
from torch.optim.lr_scheduler import StepLR
import matplotlib.pyplot as plt
import random

# Import from custom modules
from data_processing import DataProcessing
from KVMemNet import KVMemNet
import os

# --- Configuration ---
MODEL_DIM = 100
BATCH_SIZE = 64
EPOCHS = 300
LEARNING_RATE = 0.0001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- File paths for caching processed data ---
VOCAB_PATH = 'vocab.pkl'
TRAIN_DATA_PATH = 'train_preprocessed.pkl'
TEST_DATA_PATH = 'test_preprocessed.pkl'

class Dataset(Dataset):
    def __init__(self, data):
        self.data = data

    # Need len to use Dataloader
    def __len__(self):
        return len(self.data)

    # Dataloader should call
    def __getitem__(self, index):
        sample = self.data[index]
        return sample['question'], sample['keys'], sample['values'], sample['target']

def main():
    if os.path.exists(VOCAB_PATH) and os.path.exists(TRAIN_DATA_PATH) and os.path.exists(TEST_DATA_PATH):
        print("--- Loading preprocessed data from cache ---")
        with open(VOCAB_PATH, 'rb') as f:
            vocab = pickle.load(f)
        with open(TRAIN_DATA_PATH, 'rb') as f:
            train_preprocessed = pickle.load(f)
        with open(TEST_DATA_PATH, 'rb') as f:
            test_preprocessed = pickle.load(f)
        
        vocab_size = vocab.num_words()
        print(f"Loaded vocabulary with size: {vocab_size}")
        print("Data loaded successfully from cache.")
    else:
        dp = DataProcessing(DEVICE)
        # Main function to run the data processing and training pipeline.
        # 1. Load and process data
        titles, boxes = dp.load_wiki_data()
        db = dp.make_db(titles, boxes)
        # 2. Build vocabulary
        vocab = dp.make_vocab(db)
        vocab_size = vocab.num_words()
        print(f"Vocabulary size: {vocab_size}")
        
        # Split the data  
        all_names = list(db.keys())
        random.shuffle(all_names)
        # Splitting the list of people, 80% for training and the remaining 20% for testing
        split_idx = int(len(all_names) * 0.8)
        train_data = all_names[:split_idx]
        test_data = all_names[split_idx:]
        # Preprocessing data
        train_preprocessed = dp.preprocess(train_data, all_names, db, vocab.tokenize)
        test_preprocessed = dp.preprocess(test_data, all_names, db, vocab.tokenize)
        
        # Save the newly processed data to cache files
        print("\n === Saving preprocessed data to cache ===")
        with open(VOCAB_PATH, 'wb') as f:
            pickle.dump(vocab, f)
        with open(TRAIN_DATA_PATH, 'wb') as f:
            pickle.dump(train_preprocessed, f)
        with open(TEST_DATA_PATH, 'wb') as f:
            pickle.dump(test_preprocessed, f)
        print("Data cached successfully.")

    # 3. Create Datasets and DataLoaders
    training_set = Dataset(train_preprocessed)
    testing_set = Dataset(test_preprocessed)
    training_loader = DataLoader(training_set, BATCH_SIZE, shuffle=True)
    testing_loader =  DataLoader(testing_set, BATCH_SIZE, shuffle=False)

    # 4. Initialize model, optimizer, and loss function    
    model = KVMemNet(MODEL_DIM, MODEL_DIM).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    scheduler = StepLR(optimizer, step_size=125, gamma=0.1)

    # 5. Training loop
    print("\n--- Starting Model Training ---")
    model.train()
    losses = []
    for epoch in range(EPOCHS):
        total_loss = 0
        for question, key, value, target in tqdm(training_loader):
            question, key, value, target = question.to(DEVICE), key.to(DEVICE), value.to(DEVICE), target.to(DEVICE)
            # Forward Pass
            optimizer.zero_grad()
            output = model(question, key, value)
            # Loss
            embedded_values = model.B(value)
            scores = torch.bmm(output.unsqueeze(1), embedded_values.transpose(1,2)).squeeze(1)
            loss = criterion(scores, target)
            # Backward Pass
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        scheduler.step()
        losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{EPOCHS}")

    # 6. Save the trained model and vocabulary
    print("\n--- Training Complete ---")
    print("Saving model and vocabulary...")
    torch.save(model.state_dict(), 'memn2n_model.pth')
    print("Model and vocabulary saved.")

    # 7. Plotting loss
    plt.figure()
    plt.plot(losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.savefig('training_loss.png')
    plt.show()

if __name__ == '__main__':
    main()