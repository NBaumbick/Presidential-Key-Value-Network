import re
import os
import gensim.downloader
from tqdm import tqdm
import nltk
import numpy as np
import random
import torch
import json
from Vocab import Vocab

class DataProcessing:
    def __init__(self, device, name = 'dataprocessing'):
        self.glove_model = gensim.downloader.load('glove-wiki-gigaword-100')
        self.vocab_size = len(self.glove_model.key_to_index)
        self.embedding_size = 100
        self.max_length = 200
        self.device = device
        if os.path.exists('llm_templates.json'):
            with open('llm_templates.json') as f:
                self.question_templates = json.load(f)
                print("Question Templates Loaded")
        else:
            self.question_templates = {}
        
    # Stemming the text
    def simple_stemmer(self, text):
        ps=nltk.porter.PorterStemmer()
        text= [ps.stem(word) for word in text]
        return text
    
    def load_wiki_data(self, directory="wikipedia-biography-dataset"):
        train_titles = []
        train_boxes = []
        script_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir_path = os.path.join(script_dir, directory)
        with open(os.path.join(data_dir_path, "train", "train.title"), "r", encoding='utf-8') as file:
          for line in file:
            train_titles.append(line.rstrip())
        with open(os.path.join(data_dir_path, "train", "train.box"), "r", encoding='utf-8') as file:
          for line in file:
            train_boxes.append(line.rstrip())
        return train_titles, train_boxes
    
    def make_db(self, titles, boxes):
        db = {} # The DB
        
        # Iterate through titles
        if isinstance(titles, str):
            titles = [titles]
        if isinstance(boxes, str):
            boxes = [boxes]
        
        for title, box_string in tqdm(zip(titles, boxes), total=len(titles)):
            infobox_data = {}
            fields = box_string.split('\t')
            # Check for the office keyword
            if any(item.startswith("office") for item in fields):
                for field in fields:
                    parts = field.split(':', 1)
                    if len(parts) == 2:
                        key, value = parts
                        
                        # Clean the key and value
                        key = re.sub(r'_[0-9]+$', '', key).strip()
                        key = key.replace('px', ' ')
                        key = key.replace('|', ' ').replace('_', ' ').strip()
                        
                        value = value.replace("''", "").strip()
                        # Skip any keys related to images or empty values like '<none>'
                        if 'image' in key or 'logo' in key or not key or not value or value == '<none>':
                            continue
                        if key[-1] == '_':
                            key = key[:1]
                        # If the key already exists, append the new value
                        if key in infobox_data:
                            infobox_data[key] += f" {value}"
                        else:
                            infobox_data[key] = value
                if infobox_data:
                    db[title] = infobox_data

                
        return db
    
    # Convert text to glove embedding averaged
    def get_question(self, name, relation):
        # Clean the relation key for more natural language questions
        relation_text = relation.replace('_', ' ').replace('years', ' years')
        templates = self.question_templates.get(relation)
        if templates and isinstance(templates, list) and len(templates) > 0:
            temp = random.choice(templates)
            if "{name}" in temp:
                return temp.format(name=name)        
            
        # Generic templates for any key not in the template file
        generic_templates = [
            f"What is the {relation_text} of {name}?",
            f"Tell me about {name}'s {relation_text}.",
            f"Can you provide the {relation_text} for {name}?",
            f"What do you know about {name}'s {relation_text}?"
        ]
        return random.choice(generic_templates)
        
    def embed(self, text, tokenizer, max_length=200):
        tokens = tokenizer(text)
        tokens = tokens[:max_length]
        token_vec = [self.glove_model[token] for token in tokens if token in self.glove_model.key_to_index]
        if token_vec:
            avg = np.mean(token_vec, axis=0)
            return torch.tensor(avg, dtype=torch.float, device=self.device)
        else:
            return torch.zeros(self.glove_model.vector_size, device=self.device)
    
    def preprocess(self, all_names, all_keys, db, tokenizer, num_dist=10, max_mems=30):
        preprocessed = []
        facts = []
        embed_dim = self.glove_model.vector_size
        # Creating a list for all facts to process
        for name in all_names:
            data = db[name]
            for rel, val in data.items():
                facts.append((name, rel, val))
        # Iterate through every fact
        for name, rel, val in tqdm(facts, desc="Processing Facts"):
            data = db[name]
            # Template for creating question
            question = self.get_question(name, rel)
            question_embed = self.embed(question, tokenizer)
            # Create memory for the facts about each person
            mem_keys = list(data.keys())
            mem_vals = list(data.values())
            # Random facts from other people to challenge the model -> num_dist
            counter = 0
            while counter < num_dist and len(mem_vals) < max_mems:
                # Pick a random name
                rand_name = random.choice(all_keys)
                if rand_name == name:
                    continue
                # Get the data for that name
                rand_name_data = db[rand_name]
                if not rand_name_data:
                    continue
                # Pull a random fact
                dist_key = random.choice(list(rand_name_data.keys()))
                dist_val = rand_name_data[dist_key]
                mem_keys.append(dist_key)
                mem_vals.append(dist_val)
                counter +=1
            # Find the target
            target = mem_vals.index(val)
            # Custom truncate logic to ensure equal memory sizes
            if len(mem_vals) > max_mems:
                if target >= max_mems:
                    mem_vals[max_mems-1] = mem_vals[target]
                    mem_keys[max_mems-1] = mem_keys[target]
                    target = max_mems-1
                mem_keys = mem_keys[:max_mems]
                mem_vals = mem_vals[:max_mems]
            # Embed keys and values
            keys_embed = torch.stack([self.embed(key, tokenizer) for key in mem_keys])
            vals_embed = torch.stack([self.embed(val, tokenizer) for val in mem_vals])
            # Custom padding logic to ensure equal memory sizes
            padding_len = max_mems - keys_embed.shape[0]
            if padding_len > 0:
                padding = torch.zeros(padding_len, embed_dim, device=self.device)
                keys_embed = torch.cat([keys_embed, padding], dim=0)
                vals_embed = torch.cat([vals_embed, padding], dim=0)
            # Store the pre-processed tensors    
            preprocessed.append({
                'question': question_embed,
                'keys': keys_embed,
                'values': vals_embed,
                'target': torch.tensor(target, dtype=torch.long)
            })
        return preprocessed
    
    def make_vocab(self, DB):
      # Make the vocab object
      vocab = Vocab()
      # Tokenize the data by converting the entire DB into a string
      tokens = vocab.tokenize(str(DB))
      # Iterate through all the tokens (tqdm provides a progress bar)
      for t in tqdm(tokens):
          vocab.add_word(t)
      return vocab