import torch
from transformers import __version__ as transformers_version
from sentence_transformers import SentenceTransformer

def system_check():
    print("="*40)
    print("🚀 CTO-23: AI Environment Audit")
    print("="*40)

    # 1. 检查 PyTorch 与 CUDA 穿透
    print("[1] Checking Deep Learning Engine...")
    print(f"PyTorch Version: {torch.__version__}")
    
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available (WSL2 Passthrough): {cuda_available}")
    
    if cuda_available:
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")
        # 计算一下显存 (以 GB 为单位)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"Total VRAM: {vram_gb:.2f} GB")
    else:
        print("❌ WARNING: CUDA is NOT available. PyTorch is running on CPU!")

    # 2. 检查大模型工具链
    print("\n[2] Checking LLM Toolchain...")
    print(f"Transformers Version: {transformers_version}")
    
    # 3. 极简的模型加载测试 (加载一个极小的 Embedding 模型)
    print("\n[3] Testing Model Loading (I/O & Compute)...")
    try:
        # 这个模型非常小 (几十MB)，用于测试 HuggingFace 连通性
        model = SentenceTransformer('paraphrase-albert-small-v2')
        embeddings = model.encode("Hello, CTO-23. The environment is ready.")
        print(f"✅ Success! Embedding shape: {embeddings.shape}")
    except Exception as e:
        print(f"❌ Model load failed: {e}")

    print("="*40)

if __name__ == "__main__":
    system_check()