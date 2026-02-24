import torch
import torch.nn as nn

def understand_embedding():
    print("="*40)
    print("Into the Vector Space")
    print("="*40)

    token_ids = torch.tensor([15496, 2159, 0])
    print(f"【输入张量形状】: {token_ids.shape} (一维数组，长度为3)")

    embedding_layer = nn.Embedding(num_embeddings=50257, embedding_dim=4)

    vector_representation = embedding_layer(token_ids)

    vector_representation = embedding_layer(token_ids)

    print("\n【输出张量形状】:")
    print(vector_representation.shape)
    
    print("\n【机器脑海中真正的 Hello World!】:")
    print(vector_representation)
    print("="*40)

if __name__ == "__main__":
    understand_embedding()