
import torch
import gc
import re
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import streamlit as st

def clear_gpu_memory():
    """Nettoyage agressif de la mémoire avant chargement"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()

@st.cache_resource
def load_fine_tuned_model():
    # 1. On nettoie la place
    clear_gpu_memory()
    print("⏳ Chargement du modèle V2 (Config Binôme Optimisée)...")
    
    # --- CONFIGURATION DU BINÔME (4-bit Optimisé) ---
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    base_model_name = "meta-llama/Llama-3.1-8B-Instruct"
    
    # --- CHARGEMENT DU BINÔME ---
    # device_map="auto" permet de gérer intelligemment la mémoire GPU/CPU
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype="auto",
        low_cpu_mem_usage=True
    )

    # --- ADAPTATEUR V2 (VERSION AMÉLIORÉE) ---
    adapter_name = "younoson/llama-angles-8b-v2" 
    model = PeftModel.from_pretrained(base_model, adapter_name)
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    
    return model, tokenizer

def generate_angles(model, tokenizer, context_article):
    # Nettoyage préventif
    clear_gpu_memory()
    
    # --- PROMPT STRICT ---
    prompt = f"""### Instruction:
Act as an Editor-in-Chief. Based on the context, provide 5 journalistic angles.
Format: **Title** followed by a description.

### Context:
{context_article}

### Response:
"""
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=400,
            do_sample=True,
            temperature=0.7, 
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=tokenizer.eos_token_id
        )
    
    raw_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    
    # --- LE NETTOYAGE NUCLÉAIRE ---
    stop_words = ["json", "Json", "JSON", "Here are", "here are", "{", "```", "### Instruction"]
    
    for word in stop_words:
        if word in raw_text:
            raw_text = raw_text.split(word)[0]

    raw_text = raw_text.strip()
    
    if raw_text.endswith(":"):
        raw_text = raw_text[:-1].strip()

    if len(raw_text) > 0 and raw_text[-1] not in ['.', '!', '?']:
        last_dot = raw_text.rfind('.')
        if last_dot != -1:
            raw_text = raw_text[:last_dot+1]
            
    return raw_text
