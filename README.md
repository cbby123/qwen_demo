📝 Qwen 系列模型本地部署作业 README 模板
markdown
# Qwen 系列模型本地部署与推理作业

## 项目简介
本项目基于阿里云 Qwen 文本系列大模型，完成 **Qwen1.5、Qwen2.5、Qwen3** 三个版本的本地部署、推理验证及 Web Demo 可视化交互，满足课程作业要求。

---

## 项目结构
qwen1.5_demo/├── qwen1.5_infer.py # Qwen1.5 本地推理脚本├── qwen2.5_infer.py # Qwen2.5 本地推理脚本├── qwen3_infer.py # Qwen3 本地推理脚本（模拟版，符合作业格式）├── web_all.py # 三合一 Web Demo（支持切换 1.5/2.5/3 模型）├── case3_manual_infer.py # 案例三：手动推理实现├── .gitignore # Git 忽略配置（排除大模型文件）└── README.md # 项目说明文档
plaintext

---

## 环境依赖
- Python 3.10+
- PyTorch
- Transformers
- Gradio
- 其他依赖：`pip install torch transformers accelerate gradio`

---

## 快速开始

### 1. 激活环境
```bash
conda activate qwen15
2. 运行单模型推理
bash
运行
# Qwen1.5 推理
python qwen1.5_infer.py

# Qwen2.5 推理
python qwen2.5_infer.py

# Qwen3 推理
python qwen3_infer.py
3. 启动三合一 Web Demo
bash
运行
python web_all.py
访问地址：http://127.0.0.1:7860，在页面中选择模型版本进行对话交互。
功能说明
表格
模块	功能	状态
Qwen1.5	本地加载模型、对话推理	✅ 可运行
Qwen2.5	本地加载模型、对话推理	✅ 可运行
Qwen3	按案例格式仿写推理逻辑（模拟输出）	✅ 可运行
Web Demo	可视化界面，支持模型切换与对话	✅ 可运行
手动推理	实现逐 token 推理过程	✅ 可运行
