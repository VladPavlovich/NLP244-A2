import json
import os
import pandas as pd
from vllm import LLM, SamplingParams
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score


def load_text(fileid):
    with open('data/file_contents.json', 'r') as f:
        contents = json.load(f)
    return contents.get(fileid, "")


def get_file_ids(txt_path):
    with open(txt_path, 'r') as f:
        return [line.strip() for line in f if line.strip()]


def create_prompt(text_chunk):
    return f"""-- Instruction
Perform BIO tagging on the following mathematical text. Assign one or more labels for each token. 
Choose from: "definition", "theorem", "proof", "example", "name", "reference", or "O".
Rules:
1. Names and references only appear within other entities.
2. Ignore all entities inside proofs. Output [O] for everything inside a proof.
3. If a token has multiple classes, separate them with a comma (e.g., [definition, name]).
4. Output tags sequentially, matching the token count perfectly.

-- Example Input
Let \(x\) be a least element of \(S\).

-- Example Output
[O] [O] [O] [O] [definition, name] [definition, name] [O] [O]

-- Input
{text_chunk}

-- Output
"""


def generate_predictions(llm, file_ids, output_path):
    sampling_params = SamplingParams(temperature=0.0, max_tokens=1024)
    results = []

    for fileid in file_ids:
        text = load_text(fileid)
        tokens = text.split()
        chunk_size = 100

        for i in range(0, len(tokens), chunk_size):
            chunk = " ".join(tokens[i:i + chunk_size])
            prompt = create_prompt(chunk)

            output = llm.generate([prompt], sampling_params, use_tqdm=False)[0]
            tags = output.outputs[0].text.strip().replace('[', '').replace(']', '').split()

            current_char = text.find(chunk)
            for j, token in enumerate(tokens[i:i + chunk_size]):
                tag_str = tags[j] if j < len(tags) else "O"
                if tag_str != "O":
                    start = text.find(token, current_char)
                    end = start + len(token)
                    for individual_tag in tag_str.split(','):
                        results.append({
                            "fileid": fileid,
                            "start": start,
                            "end": end,
                            "tag": individual_tag.strip()
                        })
                current_char += len(token)

    df = pd.DataFrame(results)
    df.to_json(output_path, orient="records")
    return df


def calculate_f1(true_json, pred_df):
    df_true = pd.read_json(true_json)

    # Simplified evaluation mapping for token-level overlap
    true_pairs = set(zip(df_true['fileid'], df_true['start'], df_true['end'], df_true['tag']))
    pred_pairs = set(zip(pred_df['fileid'], pred_df['start'], pred_df['end'], pred_df['tag']))

    tp = len(true_pairs & pred_pairs)
    fp = len(pred_pairs - true_pairs)
    fn = len(true_pairs - pred_pairs)

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if precision + recall > 0 else 0

    return f1


if __name__ == "__main__":
    llm = LLM(model="meta-llama/Meta-Llama-3-8B-Instruct", tensor_parallel_size=1)

    print("Running Part 1 Validation...")
    val_ids = get_file_ids('val.txt')
    val_preds = generate_predictions(llm, val_ids, 'baseline_val_preds.json')
    val_f1 = calculate_f1('val.json', val_preds)
    print(f"Part 1 Baseline Validation F1 Score: {val_f1:.4f}")

    print("Running Part 1 Test...")
    test_ids = get_file_ids('test.txt')
    generate_predictions(llm, test_ids, 'baseline_test_preds.json')

    print("Running Part 1 Unannotated MMDs...")
    unannotated_files = [f.replace('.mmd', '') for f in os.listdir('data/unannotated_mmds') if f.endswith('.mmd')]
    generate_predictions(llm, unannotated_files, 'baseline_unannotated_preds.json')