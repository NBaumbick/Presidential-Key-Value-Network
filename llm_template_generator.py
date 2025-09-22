import json
import os
import pickle
import time
import requests
from tqdm import tqdm
import random

from data_processing import DataProcessing

# --- Configuration ---
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash-latest:generateContent?key="
API_KEY = "" 
REQUEST_DELAY_SECONDS = 10
MAX_RETRIES = 3
RETRY_DELAY = 5
BATCH_SIZE = 25

def call_llm_for_templates(keys):
    keys_str = ", ".join([f"'{k}'" for k in keys])
    system_prompt = (
        "You are an expert in creating high-quality, diverse training data for question-answering models. "
        "Your task is to generate natural-sounding question templates for a given list of infobox keys. "
        "The placeholder for the person's name MUST be '{name}'. Do not use any other placeholder. "
        "Your output must be a single, valid JSON object where each key is one of the input keys."
    )
    user_prompt = (
        f"For EACH of the following infobox keys: {keys_str}, generate 3 diverse question templates. "
        "Ensure variety in the sentence structure and start questions with different words (e.g., 'What', 'Who', 'When', 'Tell me about'). "
        "Return the output as a single JSON object where each key from the input list has a value that is a list of its 3 generated question template strings. "
        "For example, if the input keys are ['birth_date', 'spouse'], the output should look like: "
        "{\"birth_date\": [\"When was {name} born?\", ...], \"spouse\": [\"Who was {name} married to?\", ...]}"
    )

    properties = {}
    for key in keys:
        # For each key, we expect a list of strings.
        properties[key] = {
            "type": "ARRAY",
            "items": {"type": "STRING"}
        }

    schema = {
        "type": "OBJECT",
        "properties": properties
    }
    
    payload = {
        "contents": [{"parts": [{"text": user_prompt}]}],
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": schema
        }
    }
    generic_templates = {key: [f"What is the {key} of {{name}}?"] for key in keys}

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(f"{API_URL}{API_KEY}", json=payload)
            response.raise_for_status()
            result = response.json()
            if result.get("candidates"):
                json_text = result["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(json_text)
            else:
                return generic_templates
        except requests.exceptions.RequestException as e:
            if attempt < MAX_RETRIES - 1:
                wait_time = RETRY_DELAY * (2 ** attempt) + random.uniform(0, 1)
                print(f"Worker for key '{keys_str}' failed with {e}. Retrying in {wait_time:.2f}s")
                time.sleep(wait_time)
            else:
                print(f"Error: All retries failed for keys '{keys_str}'. Using generic template.")
                return generic_templates
        except Exception as e:
            print(f"An error occurred while processing keys '{keys_str}': {e}")
            return generic_templates
    
    return generic_templates # Fallback

def create_template_file(db, output_path='llm_templates.json'):
    print("=== Starting LLM Template Generation ===")
    
    all_keys = sorted(list({key for person_data in db.values() for key in person_data.keys()}))
    print(f"Found {len(all_keys)} unique keys to process.")

    key_batches = [all_keys[i:i + BATCH_SIZE] for i in range(0, len(all_keys), BATCH_SIZE)]
    print(f"Split into {len(key_batches)} batches of up to {BATCH_SIZE} keys each.")

    final_templates = {}
    # Iterate through the batches of keys
    for batch in tqdm(key_batches, desc="Generating Templates (Batches)"):
        template_dict = call_llm_for_templates(batch)
        if template_dict:
            for template in template_dict:
                final_templates.update(template_dict)
        
        time.sleep(REQUEST_DELAY_SECONDS)

    with open(output_path, 'w') as f:
        json.dump(final_templates, f, indent=4)
        
    print(f"\nSuccessfully generated and saved templates to '{output_path}'")
    return final_templates


def main():
    class DummyDevice:
        pass
    
    dp = DataProcessing(device=DummyDevice())
    if not os.path.exists('database.pkl'):
        print("Creating database from source files.")
        titles, boxes = dp.load_wiki_data()
        db = dp.make_db(titles, boxes)
        with open('database.pkl', 'wb') as f:
            pickle.dump(db, f)
        print("Database created and cached.")
    else:
        print("Loading cached database.")
        with open('database.pkl', 'rb') as f:
            db = pickle.load(f)
        print("Database loaded.")
    
    create_template_file(db)

if __name__ == '__main__':
    main()
