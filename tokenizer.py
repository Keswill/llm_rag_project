import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import AutoTokenizer

def understand_tokens():
    print("加载分词器")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    text = "Hello World!"

    token_ids = tokenizer.encode(text)

    print(f"人类: {text}")
    print(f"机器: {token_ids}")
    print(f"长度: {len(token_ids)}")

if __name__ == "__main__":
    understand_tokens()