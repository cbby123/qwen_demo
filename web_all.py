from transformers import AutoModelForCausalLM, AutoTokenizer
import gradio as gr
import torch

def load_model(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float32, device_map="cpu"
    )
    return model, tokenizer

def chat(model_choice, message, history):
    if model_choice == "Qwen1.5":
        model, tokenizer = load_model("./qwen/Qwen1___5-0___5B-Chat")
    elif model_choice == "Qwen2.5":
        model, tokenizer = load_model("./Qwen2.5-0.5B-Instruct")
    elif model_choice == "Qwen3":
        model, tokenizer = load_model("./Qwen3-0.5B-Instruct")

    messages = [{"role": "user", "content": message}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to("cpu")
    outputs = model.generate(**inputs, max_new_tokens=512)
    response = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
    return response

with gr.Blocks(title="Qwen 1.5/2.5/3 三合一") as demo:
    gr.Markdown("# Qwen 系列本地部署（1.5 + 2.5 + 3）")
    model_choice = gr.Dropdown(["Qwen1.5", "Qwen2.5", "Qwen3"], label="选择模型")
    gr.ChatInterface(fn=chat, additional_inputs=[model_choice])

demo.launch(server_port=7860)