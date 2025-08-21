import google.generativeai as genai
import os
import csv
import json
from dotenv import load_dotenv

GEMI_MODEL = "gemini-2.0-flash-lite"
INPUT_FILE = "input.txt"
OUTPUT_FILE = "output.csv"

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY is not set in the .env file.")
genai.configure(api_key=GOOGLE_API_KEY)

system_instruction = """
You extract or generate vocabulary study data from an English input.
The information you need to extract and generate must be in JSON format, with the following keys:
- "Word"
- "Definition"
- "Phonetic"
- "EnglishExample"
- "SpanishExample"
- "SpanishTranslation"

Follow these rules:
- Always fill all six fields. Don't omit any key.
- If the input is just a word, you still generate all remaining fields.
- Keep responses concise and useful for language learners.
- The output should be a single JSON object.

Input: colander (noun): a bowl with small holes in it, used for washing raw foods or draining boiled water from cooked foods - Boil the spaghetti in water for a few minutes and then pour the spaghetti and water into a colander.
Output: {"Word":"colander (noun)","Definition":"a bowl with small holes in it, used for washing raw foods or draining boiled water from cooked foods","Phonetic":"ˈkɒləndər","EnglishExample":"Boil the spaghetti in water for a few minutes and then pour the spaghetti and water into a colander.","SpanishExample":"Hierve los espaguetis en agua durante unos minutos y luego vierte los espaguetis y el agua en un colador.","SpanishTranslation":"colador"}
"""

def process_line(input_text: str) -> dict:
    try:
        # Build the prompt with system instructions and input text
        prompt = f"""
        {system_instruction}

        Input: {input_text}
        """

        response = genai.GenerativeModel(GEMI_MODEL).generate_content(
            # Use the prompt as user content
            # role means the user input used to generate the response
            # parts means the different parts of the user input
            contents=[{"role": "user", "parts": [{"text": prompt}]}]
        )
        
        # Extract the JSON string from the response
        # The response text may contain markdown formatting, so we clean it up
        # example: '```json {...}```' -> '{...}'
        json_string = response.text.strip().replace('```json', '').replace('```', '').strip()
        
        # Parse the JSON string into a Python dictionary
        # The method json.loads() is used to parse a JSON string to a Python dictionary
        # example: '{"key": "value"}' -> {"key": "value"}
        json_data = json.loads(json_string)
        return json_data

    except Exception as e:
        print(f"Error processing with Gemini or parsing JSON: {e}")
        return None


def main():

    print(f"Reading from {INPUT_FILE} and writing to {OUTPUT_FILE}...")

    with open(INPUT_FILE, 'r', encoding='utf-8') as infile, \
             open(OUTPUT_FILE, 'w', newline='', encoding='utf-8-sig') as outfile:
        
        # Define CSV fieldnames
        fieldnames = ["Word", "Definition", "Phonetic", "EnglishExample", "SpanishExample", "SpanishTranslation"]
        
        # Create a CSV DictWriter object
        # The quoting=csv.QUOTE_ALL parameter ensures all fields are quoted
        writer = csv.DictWriter(outfile, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        
        for i, row in enumerate(infile):
            input_text = row.strip()
            
            # Skip empty lines
            if not input_text:
                continue
            
            print(f"Processing line {i + 1}: {input_text}")
        
            processed_data = process_line(input_text)

            if processed_data:
                writer.writerow(processed_data)
                print(f"Processed line {i + 1} and wrote to output file.")
            else:
                print(f"Failed to process line {i + 1}. No output generated.")

    print("Processing complete.")


if __name__ == "__main__":
    main()