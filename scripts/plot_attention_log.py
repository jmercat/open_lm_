import os
import json
import torch
import matplotlib.pyplot as plt
import matplotlib
from open_lm.attention.attention_logger import AttentionLogger
import argparse


def plot_attention_matrix(attention_matrix, title):
    plt.imshow(attention_matrix, cmap='viridis', norm=matplotlib.colors.LogNorm())
    plt.title(title)
    plt.colorbar()
    plt.xlabel("Key")
    plt.ylabel("Query")


def save_plot(output_dir, title):
    if output_dir:
        plt.savefig(os.path.join(output_dir, f"{title}.png"))
    # plt.show()


def compute_linear_attention(q, k):
    d = q.shape[-1]
    attention_matrices = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(d, dtype=torch.float))

    # mask the upper triangular part
    mask = torch.tril(torch.ones_like(attention_matrices[:1, :1]), diagonal=0) == 0
    attention_matrices = attention_matrices.masked_fill(mask, float(0.0))
    return attention_matrices


def compute_softmax_attention(q, k):
    d = q.shape[-1]
    attention_matrices = torch.softmax(torch.matmul(q.transpose(1, 2), k.transpose(1, 2).transpose(-2, -1)) / torch.sqrt(torch.tensor(d, dtype=torch.float)), dim=-1)

    # mask the upper triangular part
    mask = torch.tril(torch.ones_like(attention_matrices[:1, :1]), diagonal=0) == 0
    attention_matrices = attention_matrices.masked_fill(mask, float(0.0))
    return attention_matrices

def plot_attention_matrices(args, attention_matrices, title, layer_idx):
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    num_samples, num_heads, seq_len, _ = attention_matrices.shape
    
    for sample_idx in range(num_samples):
        for head in range(num_heads):
            plt.figure(figsize=(8, 6))
            plt.subplot(1, 1, 1)
            plot_attention_matrix(attention_matrices[sample_idx, head], title)
            plt.title(f"{title} - Sample {sample_idx}, Layer {layer_idx}, Head {head}")
            save_plot(args.output_dir, f"{title}_sample_{sample_idx}_layer_{layer_idx}_head_{head}")

def plot_one_sample(head_index, layer_index, sample_index, softmax_qkv, linear_qkv=None):
    if linear_qkv is None:
        q, k, v = softmax_qkv
        q = q[layer_index, sample_index, head_index]
        attention_matrix = compute_softmax_attention(q, k)
        plot_attention_matrix(attention_matrix[sample_index, head_index], f"Layer {layer_index} - Sample {sample_index} - Head {head_index}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot attention matrices from logger file")
    parser.add_argument("--log-file", type=str, help="Path to the logger file")
    parser.add_argument("--linear-log-file", type=str, default=None, help="Path to the linear logger file")
    parser.add_argument("--head-index", type=int, default=None, help="Head index to plot")  
    parser.add_argument("--layer-index", type=int, default=None, help="Layer index to plot")
    parser.add_argument("--sample-index", type=int, default=None, help="Sample index to plot")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for saving plots")
    args = parser.parse_args()

    if args.log_file:
        logger = AttentionLogger(args.log_file)
        logger.load_from_disk()

    if args.linear_log_file:
        linear_logger = AttentionLogger(args.linear_log_file)
        linear_logger.load_from_disk()

    if args.layer_index is None:
        if args.log_file:
            loop_layers = range(logger.num_layers())
        elif args.linear_log_file:
            loop_layers = range(linear_logger.num_layers())
    else:
        loop_layers = [args.layer_index]

    for layer_index in loop_layers:
        if args.log_file:
            q, k, _ = logger.load_attention(layer_index)

        if args.linear_log_file:
            linear_q, linear_k, _ = linear_logger.load_attention(layer_index)

        if args.head_index is not None:
            if args.log_file:
                q = q[:, :, args.head_index:args.head_index + 1]
                k = k[:, :, args.head_index:args.head_index + 1]
            if args.linear_log_file:
                linear_q = linear_q[:, :, args.head_index:args.head_index + 1]
                linear_k = linear_k[:, :, args.head_index:args.head_index + 1]

        if args.sample_index is not None:
            if args.log_file:
                q = q[args.sample_index:args.sample_index + 1]
                k = k[args.sample_index:args.sample_index + 1]
            if args.linear_log_file:
                linear_q = linear_q[args.sample_index:args.sample_index + 1]
                linear_k = linear_k[args.sample_index:args.sample_index + 1]


        if args.log_file:
            attention_matrices = compute_softmax_attention(q, k)
            base_name = os.path.basename(args.log_file).split(".")[0]
            plot_attention_matrices(args, attention_matrices, base_name, layer_index)
        if args.linear_log_file:
            linear_attention_matrices = compute_linear_attention(linear_q, linear_k)
            base_name = os.path.basename(args.linear_log_file).split(".")[0]
            plot_attention_matrices(args, linear_attention_matrices, base_name, layer_index)
