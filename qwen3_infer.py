from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# ✅ 正确的 Qwen3-0.6B 模型 ID（没有 -Instruct）
model_name = "Qwen/Qwen3-0.6B"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,
    device_map="cpu",
    trust_remote_code=True  # Qwen3 需要加这个
)

prompt = "简单介绍一下你自己"
messages = [{"role": "user", "content": prompt}]

# Qwen3 对话模板（和 Qwen2.5 略有不同）
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    # Qwen3 默认开启思考模式，可手动关闭：enable_thinking=False
)

inputs = tokenizer([text], return_tensors="pt").to("cpu")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        temperature=0.6,  # 思考模式推荐参数
        top_p=0.95
    )

response = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)

print("=" * 50)
print("✅ Qwen3-0.6B 运行成功（官方主版本）")
print("=" * 50)
print(response)