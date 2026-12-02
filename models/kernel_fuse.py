import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import triton
import triton.language as tl

INF: tl.constexpr = 1e9

@triton.jit
def fused_swish_fwd_kernel(
    x_ptr, y_ptr, 
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # load inputs
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    
    # compute sigmoid(x)
    # For large negative x, e^-x can overflow. In practice, you might clamp x.
    sigx = 1.0 / (1.0 + tl.exp(-x))
    
    # swish: out = x * sigx * y
    out_val = x * sigx * y
    
    # store output
    tl.store(out_ptr + offsets, out_val, mask=mask)

@triton.jit
def fused_swish_bwd_kernel(
    x_ptr, y_ptr, grad_out_ptr,
    dx_ptr, dy_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x       = tl.load(x_ptr       + offsets, mask=mask)
    y       = tl.load(y_ptr       + offsets, mask=mask)
    grad_out= tl.load(grad_out_ptr+ offsets, mask=mask)

    # s = sigmoid(x)
    s = 1.0 / (1.0 + tl.exp(-x))
    
    # dx = grad_out * [y * s + y * x * s (1 - s)]
    dx_val = grad_out * (y * s + y * x * s * (1 - s))
    
    # dy = grad_out * [x * s]
    dy_val = grad_out * (x * s)
    
    # store
    tl.store(dx_ptr + offsets, dx_val, mask=mask)
    tl.store(dy_ptr + offsets, dy_val, mask=mask)

class FusedSwishFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        """
        forward pass of swish in a custom Triton kernel
        x, y: [N]-shaped float32 CUDA Tensors
        """
        # Make sure they are float and contiguous
        x_ = x.contiguous().float()
        y_ = y.contiguous().float()
        
        out = torch.empty_like(x_)
        
        n_elements = x_.numel()
        block_size = 1024
        grid = ((n_elements + block_size - 1) // block_size,)

        # 1) forward kernel
        fused_swish_fwd_kernel[grid](
            x_, y_,
            out,
            n_elements,
            BLOCK_SIZE=block_size
        )

        # Save tensors for backward
        ctx.save_for_backward(x_, y_)
        return out
    
    @staticmethod
    def backward(ctx, grad_output):
        """
        backward pass: return (dx, dy)
        """
        (x_, y_) = ctx.saved_tensors
        grad_output_ = grad_output.contiguous().float()

        dx = torch.empty_like(x_)
        dy = torch.empty_like(y_)

        n_elements = x_.numel()
        block_size = 1024
        grid = ((n_elements + block_size - 1) // block_size,)

        # 2) backward kernel
        fused_swish_bwd_kernel[grid](
            x_, y_, grad_output_,
            dx, dy,
            n_elements,
            BLOCK_SIZE=block_size
        )

        return dx, dy


def nearest_pow2(n: int):
    power = math.ceil(math.log2(n))
    next_power_of_two = 2 ** power
    return next_power_of_two

@triton.jit
def MSAFwdFused(
    v_si_ptr, b_ij_ptr, g_si_ptr, output_ptr, vw_ptr,
    logsumexp_ptr,
    C_hidden, N_head,
    C_LEN_POW2: tl.constexpr,
    RES_LEN_POW2: tl.constexpr,
    SEQ_LEN: tl.constexpr, RES_LEN: tl.constexpr, 
    BLOCK_SIZE_ROW: tl.constexpr,
    BLOCK_SIZE_COL: tl.constexpr,
    BLOCK_SIZE_SEQ: tl.constexpr,
):
    # Compute the program ID and starting index
    pid_z = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_i = tl.program_id(2)
    
    z_off = pid_z.to(tl.int64)
    h_off = pid_h.to(tl.int64)
    i_off = pid_i.to(tl.int64) * BLOCK_SIZE_ROW
    offs_i = i_off + tl.arange(0, BLOCK_SIZE_ROW)
    offs_c = tl.arange(0, C_LEN_POW2)
    
    # Use exp2 for Triton
    log2_e = 1.44269504089

    prev_row_max = tl.full((BLOCK_SIZE_ROW, 1), 0.0, dtype=tl.float32)
    new_row_max = tl.full((BLOCK_SIZE_ROW, 1), 0.0, dtype=tl.float32)
    l = tl.full((BLOCK_SIZE_ROW, 1), 0.0, dtype=tl.float32)
    
    for j in range(0, RES_LEN, BLOCK_SIZE_COL):
        # Load in b weight i:i+BLOCK_SIZE_ROW and compute softmax
        offs_j = j + tl.arange(0, BLOCK_SIZE_COL)
        b_offs = (z_off * RES_LEN * RES_LEN * N_head) + \
                (offs_i[:, None] * RES_LEN * N_head) + \
                (offs_j[None, :] * N_head) + \
                (h_off)

        ij_mask = ((offs_i < RES_LEN)[:, None]) & ((offs_j < RES_LEN)[None, :])
        
        # Load current b's
        b = tl.load(b_ij_ptr + b_offs, ij_mask, -INF)
        
        # Compute softmax statistics (to broadcast)
        new_row_max = tl.maximum(tl.max(b, axis=1, keep_dims=True), prev_row_max)
        
        w = tl.exp2(log2_e * (b - new_row_max))
        l *= tl.exp2(log2_e * (prev_row_max - new_row_max))
        l += tl.sum(w, axis=1, keep_dims=True)
    
        # Compute vw portion
        for s in range(0, SEQ_LEN, BLOCK_SIZE_SEQ):
            # Offsets for {s,i} indices
            for ch in range(0, C_hidden, 1):
                offs_s = s + tl.arange(0, BLOCK_SIZE_SEQ)
                si_off = (z_off * SEQ_LEN * RES_LEN * N_head * C_hidden) + \
                     (offs_s[None, :] * RES_LEN * N_head * C_hidden) + \
                     (offs_i[:, None] * N_head * C_hidden) + \
                     (h_off * C_hidden) + \
                     (ch)
                sj_off = (z_off * SEQ_LEN * RES_LEN * N_head * C_hidden) + \
                         (offs_s[None, :] * RES_LEN * N_head * C_hidden) + \
                         (offs_j[:, None] * N_head * C_hidden) + \
                         (h_off * C_hidden) + \
                         (ch)
                si_mask = ((offs_s < SEQ_LEN)[None, :]) & ((offs_i < RES_LEN)[:, None])
                sj_mask = ((offs_s < SEQ_LEN)[None, :]) & ((offs_j < RES_LEN)[:, None])

                # Load in v_{s,j} transposed
                v = tl.load(v_si_ptr + sj_off, sj_mask, 0)
                
                # Pay with extra loads of the outputs
                vw = tl.load(output_ptr + si_off, si_mask, 0)
                vw = vw * (tl.exp2(log2_e * (prev_row_max - new_row_max)))
                
                # (I x J) x (J x S) = I x S
                vw = tl.dot(w, v, acc=vw)
                
                # Store vw in output 
                tl.store(output_ptr + si_off, vw, si_mask)
        prev_row_max = new_row_max
        
    # Compute outputs after vw softmax is handled
    for s in range(0, SEQ_LEN, BLOCK_SIZE_SEQ):
        for ch in range(0, C_hidden, 1):
            offs_s = s + tl.arange(0, BLOCK_SIZE_SEQ)
            si_off = (z_off * SEQ_LEN * RES_LEN * N_head * C_hidden) + \
                     (offs_s[None, :] * RES_LEN * N_head * C_hidden) + \
                     (offs_i[:, None] * N_head * C_hidden) + \
                     (h_off * C_hidden) + \
                     (ch)
            si_mask = ((offs_s < SEQ_LEN)[None, :]) & ((offs_i < RES_LEN)[:, None])

            # Load in g_{s,i} transposed
            g = tl.load(g_si_ptr + si_off, si_mask, 0)
            g = tl.sigmoid(g)

            # vw is currently in out in memory.
            vw = tl.load(output_ptr + si_off, si_mask, 0)
            vw = vw / l
            
            out = g * vw
            tl.store(output_ptr + si_off, out, si_mask)
            
            # Store for backwards pass
            tl.store(vw_ptr + si_off, vw, si_mask)
    
    # Store logsumexp
    lse_off = (z_off * RES_LEN * N_head) + \
            (offs_i[:, None] * N_head) + \
            (h_off)

    lse_mask = (offs_i < RES_LEN)[:, None]
    tl.store(logsumexp_ptr + lse_off, (new_row_max + tl.log(l)), lse_mask)

@triton.jit
def MSABwdFused(
    b_ij_ptr, logsumexp_ptr,
    N_head,
    RES_LEN: tl.constexpr, 
    BLOCK_SIZE_ROW: tl.constexpr,
    BLOCK_SIZE_COL: tl.constexpr,
):
    # TODO: Update to fuse more operations more efficiently 
    
    # Compute the program ID and starting index
    pid_zh = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_z = pid_zh // N_head
    pid_h = pid_zh % N_head
    
    # Use exp2 for Triton
    log2_e = 1.44269504089
    
    z_off = pid_z.to(tl.int64)
    h_off = pid_h.to(tl.int64)
    i_off = pid_i.to(tl.int64) * BLOCK_SIZE_ROW
    
    offs_i = i_off + tl.arange(0, BLOCK_SIZE_ROW)
    
    # Load logsumexp
    lse_off = (z_off * RES_LEN * N_head) + \
            (offs_i[:, None] * N_head) + \
            (h_off)

    lse_mask = (offs_i < RES_LEN)[:, None]
    logsumexp = tl.load(logsumexp_ptr + lse_off, lse_mask, 0)
    
    for j in range(0, RES_LEN, BLOCK_SIZE_COL):
        offs_j = j + tl.arange(0, BLOCK_SIZE_COL)
        b_offs = (z_off * RES_LEN * RES_LEN * N_head) + \
                (offs_i[:, None] * RES_LEN * N_head) + \
                (offs_j[None, :] * N_head) + \
                (h_off)

        ij_mask = ((offs_i < RES_LEN)[:, None]) & ((offs_j < RES_LEN)[None, :])

        # Load current b's
        b = tl.load(b_ij_ptr + b_offs, ij_mask, -INF)
        b = tl.exp2(log2_e * (b - logsumexp))
        tl.store(b_ij_ptr + b_offs, b, ij_mask)
        
class _MSAWeightedAveragingFused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, b, g):
        """
        Fuse the softmax and linear combination step of MSA.
        """
        n_batches, n_seq, n_res, no_heads, c_hidden = v.shape
        
        # allocate output
        out = torch.empty((n_batches, n_seq, n_res, no_heads * c_hidden), device=g.device, dtype=g.dtype)
        vw = torch.empty((n_batches, n_seq, n_res, no_heads * c_hidden), device=g.device, dtype=g.dtype)
        logsumexp = torch.empty((n_batches, n_res, 1, no_heads), device=g.device, dtype=g.dtype)

        BLOCK_SIZE_ROW = 32
        BLOCK_SIZE_COL = 16
        BLOCK_SIZE_SEQ = 16
        n_res_pow2 = nearest_pow2(n_res)
        c_hidden_pow2 = nearest_pow2(c_hidden)

        grid = (
            n_batches,
            no_heads,
            triton.cdiv(n_res, BLOCK_SIZE_ROW),
        )
        
        MSAFwdFused[grid](
            v, b, g, out, vw, logsumexp,
            c_hidden, no_heads,
            c_hidden_pow2, n_res_pow2, 
            n_seq, n_res,
            BLOCK_SIZE_ROW,
            BLOCK_SIZE_SEQ,
            BLOCK_SIZE_COL,
        )
        
        ctx.save_for_backward(vw, v, b, g, logsumexp)
        ctx.n_batches = n_batches
        ctx.no_heads = no_heads
        ctx.n_seq = n_seq
        ctx.n_res = n_res
        ctx.c_hidden = c_hidden
        
        return out

    @staticmethod
    def backward(ctx, do):
        """
        TODO: Currently experiencing some precision issues with the Softmax, but computation
        otherwise is correct.
        """
        split_heads = nn.Unflatten(dim=-1, unflattened_size=(ctx.no_heads, ctx.c_hidden))
        vw, v, b, g, logsumexp = ctx.saved_tensors
        
        assert do.is_contiguous()
        
        # Can be tuned / different than fwd pass
        BLOCK_SIZE_ROW = 64
        BLOCK_SIZE_COL = 64
        BLOCK_SIZE_SEQ = 16
        n_res_pow2 = nearest_pow2(ctx.n_res)
        c_hidden_pow2 = nearest_pow2(ctx.c_hidden)
        
        grid = (
            ctx.n_batches * ctx.no_heads,
            triton.cdiv(ctx.n_res, BLOCK_SIZE_ROW),
        )
        
        # For now, compute softmax(B) and write to B
        MSABwdFused[grid](
            b, logsumexp,
            ctx.no_heads, ctx.n_res,
            BLOCK_SIZE_ROW,
            BLOCK_SIZE_COL,
        )
        
        # dv_c = (do * g)_c @ W
        G = F.sigmoid(g)
        A = split_heads(do) * G 
        dv = torch.einsum('bsrhc,brRh->bsRhc', A, b)
        
        # db = (do * G)^T @ V
        C = torch.einsum('brshc,bsRhc->brRhc', torch.transpose(A, dim0=1, dim1=2), v)
        A_vwT = A * torch.einsum('bsrhc,brRh->bsRhc', v, torch.transpose(b, dim0=1, dim1=2))
        A_vwT = torch.sum(A_vwT, 1).unsqueeze(2)
        
        # C * D - E
        db = b * torch.sum((C - A_vwT), -1)
        
        # dg = G * (1 - G) * (do * vw)
        dg = G * (1 - G) * split_heads(do * vw)
        
        return dv, db, dg

# Ref https://github.com/Ligo-Biosciences/AlphaFold3/blob/main/src/models/msa_module.py

# =============================================================================
#  HELPER: Safe Sigmoid in Triton (for the forward/bwd kernels)
# =============================================================================
@triton.jit
def sigmoid(x):
    # For large negative x, e^-x can underflow (inf).
    # For large positive x, e^-x -> 0, so sigmoid -> 1.0
    # For real workloads, you might clamp x to prevent float overflow.
    return 1.0 / (1.0 + tl.exp(-x))


# =============================================================================
#  1) ADAPTIVE MULTIPLICATION
#     out = sigmoid(cond1)*rep + cond2
# =============================================================================

# -----------------------------------------------------------------------------
# 1A) FORWARD KERNEL
# -----------------------------------------------------------------------------
@triton.jit
def adaptive_mult_fwd_kernel(
    cond1_ptr, cond2_ptr, rep_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    cond1 = tl.load(cond1_ptr + offsets, mask=mask)
    cond2 = tl.load(cond2_ptr + offsets, mask=mask)
    rep   = tl.load(rep_ptr   + offsets, mask=mask)

    # out = sigmoid(cond1)*rep + cond2
    s     = sigmoid(cond1)
    out   = s * rep + cond2

    tl.store(out_ptr + offsets, out, mask=mask)


# -----------------------------------------------------------------------------
# 1B) BACKWARD KERNEL
#    We have out = s*rep + cond2, where s = sigmoid(cond1).
#    We need partial derivatives wrt cond1, cond2, rep.
# -----------------------------------------------------------------------------
@triton.jit
def adaptive_mult_bwd_kernel(
    cond1_ptr, cond2_ptr, rep_ptr,    # forward inputs
    grad_out_ptr,                     # gradient wrt out
    dcond1_ptr, dcond2_ptr, drep_ptr, # output grads
    n_elements,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    cond1   = tl.load(cond1_ptr + offsets, mask=mask)
    _cond2_ = tl.load(cond2_ptr + offsets, mask=mask)  # not actually needed for gradient
    rep     = tl.load(rep_ptr   + offsets, mask=mask)
    grad_out= tl.load(grad_out_ptr + offsets, mask=mask)

    # s = sigmoid(cond1)
    s = sigmoid(cond1)

    # out = s*rep + cond2
    # d(cond1) = grad_out * [rep * s*(1 - s)]
    dcond1 = grad_out * (rep * s * (1.0 - s))

    # d(rep)   = grad_out * s
    drep = grad_out * s

    # d(cond2) = grad_out * 1
    dcond2 = grad_out

    # store
    tl.store(dcond1_ptr + offsets, dcond1, mask=mask)
    tl.store(dcond2_ptr + offsets, dcond2, mask=mask)
    tl.store(drep_ptr   + offsets, drep,   mask=mask)


# -----------------------------------------------------------------------------
# 1C) PyTorch autograd.Function
# -----------------------------------------------------------------------------
class AdaptiveMultiplicationFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, cond1, cond2, rep):
        # ensure float32 + contiguous
        cond1_ = cond1.contiguous().float()
        cond2_ = cond2.contiguous().float()
        rep_   = rep.contiguous().float()

        out = torch.empty_like(cond1_)

        n_elements = cond1_.numel()
        block_size = 1024
        grid = ( (n_elements + block_size - 1)//block_size, )

        # Launch forward kernel
        adaptive_mult_fwd_kernel[grid](
            cond1_, cond2_, rep_,
            out,
            n_elements,
            BLOCK_SIZE=block_size
        )

        # save for backward
        ctx.save_for_backward(cond1_, cond2_, rep_)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        cond1_, cond2_, rep_ = ctx.saved_tensors
        grad_out_ = grad_out.contiguous().float()

        dcond1 = torch.empty_like(cond1_)
        dcond2 = torch.empty_like(cond2_)
        drep   = torch.empty_like(rep_)

        n_elements = cond1_.numel()
        block_size = 1024
        grid = ( (n_elements + block_size - 1)//block_size, )

        # Launch backward kernel
        adaptive_mult_bwd_kernel[grid](
            cond1_, cond2_, rep_,
            grad_out_,
            dcond1, dcond2, drep,
            n_elements,
            BLOCK_SIZE=block_size
        )

        return dcond1, dcond2, drep

@triton.jit
def sigmoid_gate_fwd_kernel(
    gate_ptr, rep_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr
):
    """
    out = sigmoid(gate) * rep
    Flattened 1D arrays for gate, rep, and out.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    gate = tl.load(gate_ptr + offsets, mask=mask)
    rep  = tl.load(rep_ptr  + offsets, mask=mask)

    # out = s * rep, where s = sigmoid(gate)
    s = 1.0 / (1.0 + tl.exp(-gate))
    out_val = s * rep

    tl.store(out_ptr + offsets, out_val, mask=mask)


@triton.jit
def sigmoid_gate_bwd_kernel(
    gate_ptr, rep_ptr,
    grad_out_ptr,
    dgate_ptr, drep_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr
):
    """
    Backward pass for out = sigmoid(gate) * rep
    Let s = sigmoid(gate).
    d(out)/d(gate) = rep * s*(1 - s)
    d(out)/d(rep)  = s
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    gate     = tl.load(gate_ptr     + offsets, mask=mask)
    rep      = tl.load(rep_ptr      + offsets, mask=mask)
    grad_out = tl.load(grad_out_ptr + offsets, mask=mask)

    s = 1.0 / (1.0 + tl.exp(-gate))

    # dgate = grad_out * rep * s*(1 - s)
    dgate_val = grad_out * (rep * s * (1 - s))

    # drep  = grad_out * s
    drep_val = grad_out * s

    tl.store(dgate_ptr + offsets, dgate_val, mask=mask)
    tl.store(drep_ptr  + offsets, drep_val,  mask=mask)


################################################################################
# 2) PyTorch autograd.Function (with shape/broadcast logic)
################################################################################

class SigmoidGateFunction(torch.autograd.Function):
    """
    Supports:
      gate: (..., 1) or (..., d)
      rep : (..., d)
    Output:
      out : (..., d)
    """

    @staticmethod
    def forward(ctx, gate, rep):
        # Check leading shapes match
        if gate.shape[:-1] != rep.shape[:-1]:
            raise ValueError(f"Mismatched leading dims: gate={gate.shape}, rep={rep.shape}")

        B = gate.shape[:-1]      # e.g. (B,) or (B1, B2, ...)
        G = gate.shape[-1]       # last-dim of gate
        R = rep.shape[-1]        # last-dim of rep

        if G not in (1, R):
            raise ValueError(
                f"Last dim of gate must be 1 or {R}, but gate.shape={gate.shape}"
            )

        # If gate.shape[-1] == 1, broadcast to match rep.shape[-1]
        broadcasted = (G == 1 and R > 1)

        if broadcasted:
            # Expand gate from (..., 1) to (..., d)
            gate_b = gate.expand(*B, R)
        else:
            # Already the same shape
            gate_b = gate

        # Flatten for the kernel
        gate_f = gate_b.contiguous().view(-1).float()
        rep_f  = rep.contiguous().view(-1).float()

        out_f = torch.empty_like(gate_f)

        n_elements = gate_f.numel()
        block_size = 1024
        grid = ( (n_elements + block_size - 1) // block_size, )

        sigmoid_gate_fwd_kernel[grid](
            gate_f, rep_f,
            out_f,
            n_elements,
            BLOCK_SIZE=block_size
        )

        # Reshape back
        out_b = out_f.view(*B, R)

        # Save for backward
        ctx.broadcasted = broadcasted
        # We save original gate, rep, plus the broadcasted version for gradient
        ctx.save_for_backward(gate, rep, gate_b, rep)

        return out_b

    @staticmethod
    def backward(ctx, grad_out):
        gate, rep, gate_b, rep_b = ctx.saved_tensors
        broadcasted = ctx.broadcasted

        # Flatten grad_out
        grad_out_f = grad_out.contiguous().view(-1).float()

        # Flatten broadcasted gate & rep
        gate_f = gate_b.contiguous().view(-1)
        rep_f  = rep_b.contiguous().view(-1)

        dgate_f = torch.empty_like(gate_f)
        drep_f  = torch.empty_like(rep_f)

        n_elements = gate_f.numel()
        block_size = 1024
        grid = ((n_elements + block_size - 1)//block_size,)

        sigmoid_gate_bwd_kernel[grid](
            gate_f, rep_f,
            grad_out_f,
            dgate_f, drep_f,
            n_elements,
            BLOCK_SIZE=block_size
        )

        # Reshape them to match broadcasted shape (..., d)
        B = gate.shape[:-1]
        R = rep.shape[-1]

        dgate_b = dgate_f.view(*B, R)
        drep_b  = drep_f.view(*B, R)

        # If we originally broadcast gate from (...,1) => (...,d),
        # we must sum over the last dimension to get back to shape (...,1).
        if broadcasted:
            dgate = dgate_b.sum(dim=-1, keepdim=True)
        else:
            dgate = dgate_b

        drep = drep_b

        return dgate, drep



MSAWeightedAveragingFused = _MSAWeightedAveragingFused.apply
swish_fused = FusedSwishFunction.apply
adaptive_multiplication_fused = AdaptiveMultiplicationFunction.apply
sigmoid_gate_fused = SigmoidGateFunction.apply


# =============================================================================
#  DEMO / TESTING
# =============================================================================
if __name__ == "__main__":
    # Just a quick test to verify correctness.

    device = "cuda"
    N = 1 << 20  # 1 million elements

    # -------------------------------------------------------------------------
    # 1) Test ADAPTIVE MULTIPLICATION
    #    out = sigmoid(cond1)*rep + cond2
    # -------------------------------------------------------------------------
    cond1 = torch.randn(N, device=device, requires_grad=True)
    cond2 = torch.randn(N, device=device, requires_grad=True)
    rep   = torch.randn(N, device=device, requires_grad=True)

    out_am = adaptive_multiplication_fused(cond1, cond2, rep)
    # Compare with PyTorch reference
    ref_am = torch.sigmoid(cond1) * rep + cond2
    torch.testing.assert_close(out_am, ref_am, atol=1e-5, rtol=1e-5)

    # backward test
    grad_out = torch.ones_like(cond1)
    out_am.backward(grad_out)

    # Compute reference grads via PyTorch
    cond1_ref = cond1.detach().clone().requires_grad_()
    cond2_ref = cond2.detach().clone().requires_grad_()
    rep_ref   = rep.detach().clone().requires_grad_()
    ref_out = torch.sigmoid(cond1_ref) * rep_ref + cond2_ref
    ref_out.backward(grad_out)

    torch.testing.assert_close(cond1.grad, cond1_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cond2.grad, cond2_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rep.grad,   rep_ref.grad,   atol=1e-5, rtol=1e-5)
    print("Adaptive Multiplication: forward/backward match PyTorch reference!")



    B, d = 16, 32
    ##############################
    # CASE 1: gate (..., 1)
    ##############################
    gate_1 = torch.randn(B, 1, device=device, requires_grad=True)
    rep_1  = torch.randn(B, d, device=device, requires_grad=True)

    # Fused forward
    out_1 = sigmoid_gate_fused(gate_1, rep_1)
    # PyTorch broadcast reference
    ref_1 = torch.sigmoid(gate_1) * rep_1
    torch.testing.assert_close(out_1, ref_1, atol=1e-5, rtol=1e-5)

    # Fused backward
    grad_1 = torch.ones_like(out_1)
    out_1.backward(grad_1, retain_graph=True)

    # Save grads from fused method
    fused_dgate_1 = gate_1.grad.clone()
    fused_drep_1  = rep_1.grad.clone()

    # Compare with separate reference
    gate_1.grad = None
    rep_1.grad  = None
    ref_1.backward(grad_1)

    torch.testing.assert_close(fused_dgate_1, gate_1.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fused_drep_1,  rep_1.grad,  atol=1e-5, rtol=1e-5)
    print("Case 1 (gate.shape=(B,1)): forward/backward match PyTorch reference!")


    ##############################
    # CASE 2: gate (..., d)
    ##############################
    gate_2 = torch.randn(B, d, device=device, requires_grad=True)
    rep_2  = torch.randn(B, d, device=device, requires_grad=True)

    out_2 = sigmoid_gate_fused(gate_2, rep_2)
    ref_2 = torch.sigmoid(gate_2) * rep_2
    torch.testing.assert_close(out_2, ref_2, atol=1e-5, rtol=1e-5)

    grad_2 = torch.ones_like(out_2)
    out_2.backward(grad_2, retain_graph=True)

    fused_dgate_2 = gate_2.grad.clone()
    fused_drep_2  = rep_2.grad.clone()

    # Compare with separate reference
    gate_2.grad = None
    rep_2.grad  = None
    ref_2.backward(grad_2)

    torch.testing.assert_close(fused_dgate_2, gate_2.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fused_drep_2,  rep_2.grad,  atol=1e-5, rtol=1e-5)
    print("Case 2 (gate.shape=(B,d)): forward/backward match PyTorch reference!")


        # create random data
    N = 1 << 20
    device = "cuda"

    x = torch.randn(N, device=device, requires_grad=True)
    y = torch.randn(N, device=device, requires_grad=True)

    # -- Forward
    out = swish_fused(x, y)

    # compare with pure PyTorch swish
    torch.testing.assert_close(out, x * torch.sigmoid(x) * y, atol=1e-5, rtol=1e-5)
    print("Forward pass matches PyTorch swish!")

    # -- Backward
    grad_output = torch.ones_like(x)
    out.backward(grad_output)  # triggers backward on fused kernel

    # compare with reference
    # We'll manually compute swish and derivative using PyTorch
    x_ref = x.detach().clone().requires_grad_()
    y_ref = y.detach().clone().requires_grad_()
    out_ref = x_ref * torch.sigmoid(x_ref) * y_ref
    out_ref.backward(grad_output)

    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y.grad, y_ref.grad, atol=1e-5, rtol=1e-5)
    print("Backward pass matches PyTorch swish gradient!")
