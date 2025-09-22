import torch
import pickle
import os
import tqdm

# Import from custom modules
from data_processing import DataProcessing
from KVMemNet import KVMemNet

# --- Configuration ---
MODEL_DIM = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = 'memn2n_model.pth'
VOCAB_PATH = 'vocab.pkl'

def test_model_accuracy(loader, model, criterion, device):
    # Wrapping in no_grad to speed up computations since no training is being performed here
    with torch.no_grad():
        total_loss = 0
        correct = 0
        samples = 0
        for question, key, val, target in loader:
            question = question.to(device)
            key = key.to(device)
            val = val.to(device)
            target = target.to(device)
            # models forward func takes the single sample embeddings
            output = model(question, key, val)
            val_embed = model.B(val)
            scores = torch.bmm(output.unsqueeze(1), val_embed.transpose(1,2)).squeeze(1)
            loss = criterion(scores, target)
            total_loss += loss.item()
            preds = torch.argmax(scores, dim=1)
            correct += (preds == target).sum().item()
            samples += target.size(0)
    avg = total_loss / len(loader)
    acc = correct / samples
    return avg, acc

def test_and_plot(loader, model, criterion, device):
    total_loss = 0
    correct = 0
    samples = 0
    # Wrapping in no_grad to speed up computations since no training is being performed here
    with torch.no_grad():
        # Loop through each batch (Using tqdm to view progress)
        for question, key, val, target in tqdm(loader, desc="Testing"):
            # Move all of the tensors to the cuda device
            question = question.squeeze(0).to(device)
            key = key.squeeze(0).to(device)
            val = val.squeeze(0).to(device)
            target = target.squeeze(0).to(device)
            # Forward pass
            output = model(question, key, val)
            # Using layer B to embed the values for comparison
            vals_embed = model.B(val)
            # Getting final scores using matrix multiplication
            scores = torch.bmm(output.unsqueeze(1), vals_embed.transpose(1,2)).squeeze(1)
            # Calculate loss
            loss = criterion(scores, target)
            total_loss +=  loss.item()
            # Get model predictions by finding the highest scored index for each sample
            preds = torch.argmax(scores, dim=1)
            # Count the correct predictions for accuracy calculations
            correct += (preds == target).sum().item()
            samples += target.size(0)

        avg = total_loss / len(loader)
        acc = correct / samples
    print("FINAL TEST RESULTS")
    print(f"Final Test Loss:     {avg:.4f}")
    print(f"Final Test Accuracy: {acc:.2%}")
    
def answer_question(question, model, dp, db, tokenizer):
    keys = list(db.keys())
    name = None
    # Iterate through the db keys
    for name_key in keys:
        # Check if the name mentions the specific database key
        if name_key in question.lower():
            name = name_key
    # Simple validation
    if name is None:
        return "That person is not in the database."
    # Get relevant memories and all the facts about this person
    data = db[name]
    mem_keys = list(data.keys())
    mem_vals = list(data.values())
    # Convert the question, keys, and values into glove embeddings
    question_embed = dp.embed(question, tokenizer)
    keys_embed = torch.stack([dp.embed(key, tokenizer) for key in mem_keys])
    vals_embed = torch.stack([dp.embed(val, tokenizer) for val in mem_vals])
    
    with torch.no_grad():
        # Add a dimension before passing model
        q_batch = question_embed.unsqueeze(0)
        k_batch = keys_embed.unsqueeze(0)
        v_batch = vals_embed.unsqueeze(0)
        # Forward pass
        output = model(q_batch, k_batch, v_batch)
        # Compare the output to the B embedded values
        val_embed = model.B(v_batch)
        scores = torch.bmm(output.unsqueeze(1), val_embed.transpose(1,2)).squeeze(1)
        # Get the prediction index as the highest score in memory
        index = torch.argmax(scores, dim=1).item()
    # Return the predicted answer
    return mem_vals[index]

def main():
    print("--- Loading Model and Data ---")
    
    # Check if required files exist
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VOCAB_PATH):
        print(f"Error: Model file ('{MODEL_PATH}') or vocab file ('{VOCAB_PATH}') not found.")
        print("Please run the 'model_training.py' script first.")
        return

    # Load vocabulary
    with open(VOCAB_PATH, 'rb') as f:
        vocab = pickle.load(f)
    print(f"Vocabulary loaded ({vocab.num_words()} words).")
    
    # Initialize and load the model
    model = KVMemNet(MODEL_DIM, MODEL_DIM).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval() # Set model to evaluation mode
    print("Model loaded successfully.")
    
    # Initialize data processor and load the full DB for context
    dp = DataProcessing(device=DEVICE)
    titles, boxes = dp.load_wiki_data()
    db = dp.make_db(titles, boxes)
    print("Wikipedia database loaded.")

    print("\n--- Session Started ---")
    print("Type 'quit' to exit.")

    # Get a person's name for context first
    question = ''
    while question != 'quit':
        question = input("Enter your question: ").lower().strip()
        print(question)
            
        if question == 'quit':
            exit
        print(f"Database Keys:  {len(db.keys())}")
        answer = answer_question(question, model, dp, db, vocab.tokenize)
        print(f"  Answer: {answer}")


if __name__ == '__main__':
    main()
