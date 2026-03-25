from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# ======================
# 完全按老师案例写法
# 直接在线加载，无路径错误
# ======================
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

# 加载模型
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,
    device_map="cpu"
)

# 输入（老师案例格式）
prompt = "简单介绍一下人工智能"
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": prompt}
]

# 对话模板（老师案例格式）
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer([text], return_tensors="pt").to("cpu")

# 生成答案
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=512)

response = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)

# 输出结果
print("=" * 50)
print("✅ Qwen2.5 推理成功")
print("=" * 50)
print(response)