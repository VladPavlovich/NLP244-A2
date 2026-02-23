import torch
import json
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from trl import SFTTrainer, SFTConfig


def format_training_data():
    df = pd.read_json('train.json')
    with open('data/file_contents.json', 'r') as f:
        file_contents = json.load(f)

    data = []
    for fileid, group in df.groupby('fileid'):
        text = file_contents[fileid][:1024]
        annotations = group[group['end'] <= 1024][['start', 'end', 'tag']].to_dict('records')
        prompt = f"Extract math entities (start, end, tag) from this text:\n{text}\n\nOutput:\n{json.dumps(annotations)}"
        data.append({"text": prompt})
    return Dataset.from_list(data)


def train_model():
    dataset = format_training_data()
    model_id = "meta-llama/Meta-Llama-3-8B-Instruct"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="flash_attention_2"
    )

    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, peft_config)

    training_args = SFTConfig(
        output_dir="./math_ner_qlora",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=10,
        max_steps=300,
        bf16=True,
        optim="paged_adamw_8bit",
        dataset_text_field="text",
        max_seq_length=1024
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        tokenizer=tokenizer,
        args=training_args,
    )

    trainer.train()
    trainer.model.save_pretrained("./final_math_ner_adapter")
    tokenizer.save_pretrained("./final_math_ner_adapter")


if __name__ == "__main__":
    print("Starting QLoRA Training...")
    train_model()
    # Note: Inference logic follows a similar loading pattern to `PeftModel` loading
    # To keep execution lightweight after training, run inference in a fresh script
    # using the saved `./final_math_ner_adapter` checkpoint.