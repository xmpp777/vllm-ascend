"""Traceable torch-op wrapper around DeepGEMM's mega_mhc.

DeepGEMM exposes mega_mhc as a pybind11 function with out-parameters, which
torch.compile/Dynamo cannot trace.  This module registers it as an opaque
torch.library custom op with a FakeTensor implementation so it can live inside
the compiled DeepseekV41 decoder layer (FULL decode graph).
"""
import torch

_custom_op = getattr(torch.library, "custom_op", None)

if _custom_op is not None:

    @_custom_op("vllm_ascend_dg::mega_mhc", mutates_args=())
    def mega_mhc(
        x: torch.Tensor,
        residual: torch.Tensor,
        shifted_prev_mix: torch.Tensor,
        post_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
        fn: torch.Tensor,
        mix_scales: torch.Tensor,
        mix_bases: torch.Tensor,
        rmsnorm_weight: torch.Tensor,
        hc_mult: int,
        hc_norm_eps: float,
        hc_pre_eps: float,
        hc_post_scale: float,
        sinkhorn_eps: float,
        num_sinkhorn_iters: int,
        rmsnorm_eps: float,
        rmsnorm_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        import deep_gemm

        if getattr(deep_gemm, "mega_mhc_num_aic_cores", None) != 28:
            raise RuntimeError("MegaMHC requires the 28-core DeepGEMM-Ascend build")

        num_tokens = x.shape[0]
        new_residual = torch.empty_like(residual)
        new_prev_mix = torch.empty((num_tokens, hc_mult, 1), dtype=torch.float32, device=x.device)
        new_post_mix = torch.empty((num_tokens, hc_mult, 1), dtype=torch.float32, device=x.device)
        new_comb_res_mix = torch.empty_like(comb_res_mix)
        y_bf16 = torch.empty_like(x)
        deep_gemm.mega_mhc(
            x=x,
            residual=residual,
            shifted_prev_mix=shifted_prev_mix,
            post_mix=post_mix,
            comb_res_mix=comb_res_mix,
            fn=fn,
            mix_scales=mix_scales,
            mix_bases=mix_bases,
            hc_mult=hc_mult,
            hc_norm_eps=hc_norm_eps,
            hc_pre_eps=hc_pre_eps,
            hc_post_scale=hc_post_scale,
            sinkhorn_eps=sinkhorn_eps,
            num_sinkhorn_iters=num_sinkhorn_iters,
            rmsnorm_weight=rmsnorm_weight,
            rmsnorm_eps=rmsnorm_eps,
            rmsnorm_scale=rmsnorm_scale,
            new_residual=new_residual,
            new_prev_mix=new_prev_mix,
            new_post_mix=new_post_mix,
            new_comb_res_mix=new_comb_res_mix,
            y_bf16=y_bf16,
        )
        return new_residual, new_prev_mix, new_post_mix, new_comb_res_mix, y_bf16

    @mega_mhc.register_fake
    def _mega_mhc_fake(
        x: torch.Tensor,
        residual: torch.Tensor,
        shifted_prev_mix: torch.Tensor,
        post_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
        fn: torch.Tensor,
        mix_scales: torch.Tensor,
        mix_bases: torch.Tensor,
        rmsnorm_weight: torch.Tensor,
        hc_mult: int,
        hc_norm_eps: float,
        hc_pre_eps: float,
        hc_post_scale: float,
        sinkhorn_eps: float,
        num_sinkhorn_iters: int,
        rmsnorm_eps: float,
        rmsnorm_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        num_tokens = x.shape[0]
        return (
            torch.empty_like(residual),
            torch.empty((num_tokens, hc_mult, 1), dtype=torch.float32, device=x.device),
            torch.empty((num_tokens, hc_mult, 1), dtype=torch.float32, device=x.device),
            torch.empty_like(comb_res_mix),
            torch.empty_like(x),
        )

else:  # pragma: no cover - older torch without torch.library.custom_op
    mega_mhc = None
