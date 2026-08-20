import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadDifferentialCrossAttention(nn.Module):
    """
    Multi-Head Differential Cross-Attention Mechanism.

    Cross-attention variant where:
    - Queries (Q) come from the decoder/target sequence
    - Keys (K) and Values (V) come from the encoder/source sequence

    This allows the model to attend to encoder representations while processing decoder inputs.
    """

    def __init__(self, d_model, num_heads, lambda_init, use_causal_mask=False, dropout=0.0, temperature=1.0):
        """
        Args:
            d_model (int): Dimension of the model. Must be divisible by num_heads.
            num_heads (int): Number of attention heads.
            lambda_init (float): Initial value for lambda.
            use_causal_mask (bool): Whether to apply causal masking.
                                   Typically False for cross-attention.
            dropout (float): Dropout rate for attention weights.
            temperature (float): Temperature parameter for scaling attention scores.
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.use_causal_mask = use_causal_mask

        self.temperature = temperature

        # Linear projections for queries (from target), keys and values (from source)
        # Project to 2 * d_head per head for differential attention
        self.W_q = nn.Linear(d_model, 2 * self.d_head * num_heads, bias=False)
        self.W_k = nn.Linear(d_model, 2 * self.d_head * num_heads, bias=False)
        self.W_v = nn.Linear(d_model, 2 * self.d_head * num_heads, bias=False)
        self.W_o = nn.Linear(2 * self.d_head * num_heads, d_model, bias=False)

        # Learnable parameters for lambda reparameterization
        self.lambda_q1 = nn.Parameter(torch.randn(num_heads, self.d_head))
        self.lambda_k1 = nn.Parameter(torch.randn(num_heads, self.d_head))
        self.lambda_q2 = nn.Parameter(torch.randn(num_heads, self.d_head))
        self.lambda_k2 = nn.Parameter(torch.randn(num_heads, self.d_head))

        self.lambda_init = lambda_init

        # Scale parameter for RMSNorm
        self.rms_scale = nn.Parameter(torch.ones(2 * self.d_head))
        self.eps = 1e-5  # Epsilon for numerical stability

        # Initialize weights
        self._reset_parameters()

        self.dropout = nn.Dropout(dropout)

        self.attn_hook_helper = nn.Identity()  # Hook helper for attention weights

    def _reset_parameters(self):
        """
        Initialize parameters for improved training stability.
        """
        nn.init.xavier_uniform_(self.W_q.weight)
        nn.init.xavier_uniform_(self.W_k.weight)
        nn.init.xavier_uniform_(self.W_v.weight)
        nn.init.xavier_uniform_(self.W_o.weight)
        nn.init.constant_(self.rms_scale, 1.0)

    def forward(self, X_target, X_source, source_mask=None):
        """
        Forward pass for Multi-Head Differential Cross-Attention.

        Args:
            X_target (Tensor): Target/decoder input of shape (batch, target_len, d_model).
                              Queries are computed from this.
            X_source (Tensor): Source/encoder input of shape (batch, source_len, d_model).
                              Keys and values are computed from this.
            source_mask (Tensor, optional): Mask for source sequence of shape
                                           (batch, 1, 1, source_len) or (batch, 1, target_len, source_len).
                                           True/1 indicates positions to attend to.
                                           False/0 indicates positions to mask out.

        Returns:
            Tensor: Output tensor after applying differential cross-attention.
                   Shape: (batch, target_len, d_model)
        """
        batch, N_target, d_model = X_target.shape
        N_source = X_source.shape[1]

        # Project inputs
        # Q comes from target sequence
        Q = self.W_q(X_target)  # Shape: (batch, N_target, 2 * num_heads * d_head)
        # K and V come from source sequence
        K = self.W_k(X_source)  # Shape: (batch, N_source, 2 * num_heads * d_head)
        V = self.W_v(X_source)  # Shape: (batch, N_source, 2 * num_heads * d_head)

        # Reshape and permute for multi-head attention
        Q = Q.view(batch, N_target, self.num_heads, 2 * self.d_head).transpose(1, 2)
        K = K.view(batch, N_source, self.num_heads, 2 * self.d_head).transpose(1, 2)
        V = V.view(batch, N_source, self.num_heads, 2 * self.d_head).transpose(1, 2)
        # Shapes: Q: (batch, num_heads, N_target, 2*d_head)
        #         K, V: (batch, num_heads, N_source, 2*d_head)

        # Split Q and K into Q1, Q2 and K1, K2
        Q1, Q2 = Q.chunk(2, dim=-1)  # Each: (batch, num_heads, N_target, d_head)
        K1, K2 = K.chunk(2, dim=-1)  # Each: (batch, num_heads, N_source, d_head)

        # Compute lambda using reparameterization
        lambda_q1_dot_k1 = torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float()
        lambda_q2_dot_k2 = torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float()
        lambda_val = torch.exp(lambda_q1_dot_k1) - torch.exp(lambda_q2_dot_k2) + self.lambda_init

        # Expand lambda_val: (batch, num_heads, 1, 1)
        lambda_val = lambda_val.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)

        # ------------------- Masking Implementation ------------------- #
        # Create attention mask
        mask = None

        # 1. Causal mask (usually not used in cross-attention, but available if needed)
        if self.use_causal_mask:
            # Causal mask shape: (1, 1, N_target, N_source)
            # For cross-attention with causal property, target position i can only attend
            # to source positions up to i (if sequences are aligned)
            causal_mask = torch.tril(
                torch.ones((N_target, N_source), device=X_target.device)
            ).unsqueeze(0).unsqueeze(0)
            mask = causal_mask.masked_fill(causal_mask == 0, float('-inf')).masked_fill(
                causal_mask == 1, 0.0
            )

        # 2. Source padding mask
        if source_mask is not None:
            # Convert boolean mask to additive mask
            # source_mask: True for valid positions, False for padding
            if source_mask.dtype == torch.bool:
                source_mask = source_mask.float().masked_fill(source_mask == False, float('-inf'))
                source_mask = source_mask.masked_fill(source_mask == 1.0, 0.0)

            # Ensure correct shape: (batch, 1, 1, N_source) or (batch, 1, N_target, N_source)
            if source_mask.dim() == 3:  # (batch, 1, source_len)
                source_mask = source_mask.unsqueeze(2)  # (batch, 1, 1, source_len)

            # Combine masks
            if mask is None:
                mask = source_mask
            else:
                mask = mask + source_mask
        # ---------------------------------------------------------------- #

        # Compute attention scores
        scaling = 1 / math.sqrt(self.d_head)
        A1 = torch.matmul(Q1, K1.transpose(-2, -1)) * scaling  # (batch, num_heads, N_target, N_source)
        A2 = torch.matmul(Q2, K2.transpose(-2, -1)) * scaling  # (batch, num_heads, N_target, N_source)

        # Apply mask if present
        if mask is not None:
            A1 = A1 + mask
            A2 = A2 + mask

        # Apply softmax to get attention weights
        attention1 = F.softmax(A1 / self.temperature, dim=-1)  # (batch, num_heads, N_target, N_source)
        attention2 = F.softmax(A2 / self.temperature, dim=-1)  # (batch, num_heads, N_target, N_source)
        attention = attention1 - lambda_val * attention2  # Differential attention
        attention = self.attn_hook_helper(attention)  # Hook for attention weights
        attention = self.dropout(attention)

        # Apply attention weights to values
        O = torch.matmul(attention, V)  # (batch, num_heads, N_target, 2*d_head)

        # Normalize each head independently using RMSNorm
        O_reshaped = O.contiguous().view(batch * self.num_heads, N_target, 2 * self.d_head)

        # Compute RMSNorm
        rms_norm = torch.sqrt(O_reshaped.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        O_normalized = (O_reshaped / rms_norm) * self.rms_scale

        # Reshape back
        O_normalized = O_normalized.view(batch, self.num_heads, N_target, 2 * self.d_head)

        # Scale the normalized output
        O_normalized = O_normalized * (1 - self.lambda_init)

        # Concatenate all heads
        O_concat = O_normalized.transpose(1, 2).contiguous().view(
            batch, N_target, self.num_heads * 2 * self.d_head
        )

        # Final linear projection
        out = self.dropout(self.W_o(O_concat))  # (batch, N_target, d_model)

        return out
