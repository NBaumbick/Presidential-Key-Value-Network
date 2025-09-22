# Key-Value Memory Network for Wikipedia QA

This project implements a Key-Value Memory Network (KV-MemN2N) in PyTorch to perform question answering on a processed version of the Wikipedia Biography Dataset. 
The model learns to retrieve the correct fact (value) from a person's infobox (memory) based on a given question about a specific attribute (key).

This repository is structured as a modular Python project, converted from an initial Jupyter Notebook implementation.

---

## Setup and Installation

### Prerequisites
- Python 3.8+
- The [Wikipedia Biography Dataset](https://www.cs.cmu.edu/~ark/BioNet/) (ensure the `wikipedia-biography-dataset` folder is in the root of the project).

### Installation

1.  **Clone the repository:**
    git clone <your-repo-url>
    cd <your-repo-folder>
    

2.  **Create a virtual environment (recommended):**
    python -m venv venv
    source venv/bin/activate  # On Windows use `venv\Scripts\activate`
  

3.  **Install the required packages:**
    pip install -r requirements.txt
    

---

## Usage

The project is split into two main phases: training the model and making predictions.

### 1. Training the Model

To train the network, run the `model_training.py` script from your terminal. The script will automatically handle data processing, caching, training, and saving the final model.

python model_training.py

On the first run, this will take a significant amount of time to load the GloVe model and process the entire dataset. Subsequent runs will be much faster as they will use the cached data in the cache/ directory.

After training, a trained_model/ directory will be created containing the memn2n_model.pth and vocab.pkl files.

2. Answering Questions
Once the model is trained, you can run the interactive testing script to ask it questions.

python model_testing.py

The script will load the trained model and prompt you to enter a person's name for context, followed by a question about them.

Example Session:

Enter your question: what was george washington's office?
  Answer: 1st president of the united states

File Descriptions
KVMemNet.py: Contains the PyTorch nn.Module class for the Key-Value Memory Network. This script defines the core architecture of the model.

Vocab.py: A helper class for creating and managing the vocabulary, including word-to-index mappings.

data_processing.py: A class-based module responsible for all data wrangling. It loads the raw text files, cleans the infobox data, pre-embeds text using GloVe, and prepares the final data structures for training.

model_training.py: The main executable for training the model. It orchestrates the data processing, defines the Dataset and DataLoader, runs the training loop, and saves the final artifacts.

model_testing.py: An interactive script for loading the trained model and using it for inference.

requirements.txt: A list of all Python dependencies required for the project.
