from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"  # если она есть на HF (проверьте доступ)
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")

prompt = "Кратко опиши преимущества подписки Премиум в трех предложениях."
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

outputs = model.generate(
    **inputs,
    max_new_tokens=150,
    num_beams=4,
    num_return_sequences=4,
    early_stopping=True,
    do_sample=False
)

for i, output in enumerate(outputs):
    print(f"Гипотеза {i+1}:\n{tokenizer.decode(output, skip_special_tokens=True)}\n{'-'*40}")
