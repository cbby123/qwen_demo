import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 本地模型路径（确保和你已下载的路径一致）
model_path = "./qwen/Qwen1___5-0___5B-Chat"

print("✅ 正在加载模型...")
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float32,
    device_map="cpu"  # 强制使用CPU，保证兼容性
).eval()  # 评估模式

# 输入提示词（可以改成你想测试的任何问题）
prompt = "简单介绍一下成都东软学院"
print(f"\n📝 输入: {prompt}")
print("\n🤖 模型生成 (逐token):\n")

# 手动实现自回归生成（案例三核心）
inputs = tokenizer(prompt, return_tensors="pt").to("cpu")
input_ids = inputs["input_ids"]

with torch.no_grad():
    for _ in range(100):  # 最多生成100个token
        outputs = model(input_ids)
        next_token_logits = outputs.logits[:, -1, :]
        next_token_id = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
        
        # 拼接输入，继续生成
        input_ids = torch.cat([input_ids, next_token_id], dim=-1)
        
        # 解码并打印结果
        token_str = tokenizer.decode(next_token_id[0], skip_special_tokens=True)
        print(token_str, end="", flush=True)

print("\n\n✅ 案例三 手动推理完成！")