from typing import NamedTuple
import torch.nn as nn
import torch

if torch.cuda.is_available():
    from fused_ssim_cuda import fusedssim, fusedssim_backward, fusedssim_backward_img2
elif torch.mps.is_available():
    from fused_ssim_mps import fusedssim, fusedssim_backward, fusedssim_backward_img2
elif hasattr(torch, "xpu") and torch.xpu.is_available():
    from fused_ssim_xpu import fusedssim, fusedssim_backward, fusedssim_backward_img2


allowed_padding = ["same", "valid"]


class FusedSSIMMap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, C1, C2, img1, img2, padding="same", train=True):
        ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12, dm_dmu2, dm_dsigma2_sq = (
            fusedssim(C1, C2, img1, img2, train)
        )

        if padding == "valid":
            ssim_map = ssim_map[:, :, 5:-5, 5:-5]

        ctx.save_for_backward(
            img1.detach(),
            img2.detach(),
            dm_dmu1,
            dm_dsigma1_sq,
            dm_dsigma12,
            dm_dmu2,
            dm_dsigma2_sq,
        )
        ctx.C1 = C1
        ctx.C2 = C2
        ctx.padding = padding

        return ssim_map

    @staticmethod
    def backward(ctx, opt_grad):
        img1, img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12, dm_dmu2, dm_dsigma2_sq = (
            ctx.saved_tensors
        )
        C1, C2, padding = ctx.C1, ctx.C2, ctx.padding
        dL_dmap = opt_grad
        if padding == "valid":
            dL_dmap = torch.zeros_like(img1)
            dL_dmap[:, :, 5:-5, 5:-5] = opt_grad

        grad_img1 = fusedssim_backward(
            C1, C2, img1, img2, dL_dmap, dm_dmu1, dm_dsigma1_sq, dm_dsigma12
        )
        grad_img2 = fusedssim_backward_img2(
            C1, C2, img1, img2, dL_dmap, dm_dmu2, dm_dsigma2_sq, dm_dsigma12
        )

        return None, None, grad_img1, grad_img2, None, None


def fused_ssim(img1, img2, padding="same", train=True):
    C1 = 0.01**2
    C2 = 0.03**2

    assert padding in allowed_padding

    img1 = img1.contiguous()
    map = FusedSSIMMap.apply(C1, C2, img1, img2, padding, train)
    return map.mean()


class _FusedSSIMMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, img1, img2, grad_enabled):
        from fused_ssim_cuda import fusedssim_mean_forward

        grad1, grad2 = ctx.needs_input_grad[:2]
        mean, image_grad, target_grad = fusedssim_mean_forward(
            0.01**2, 0.03**2, img1, img2, grad_enabled and grad1, grad_enabled and grad2
        )
        ctx.save_for_backward(image_grad, target_grad)
        return mean

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        image_grad, target_grad = ctx.saved_tensors
        return (
            None if image_grad is None else grad_output * image_grad,
            None if target_grad is None else grad_output * target_grad,
            None,
        )


def fused_ssim_mean(img1, img2):
    """Mean SSIM with zero padding on NVIDIA CUDA.

    Both inputs must be dense, nonempty float32 NCHW tensors with matching
    shapes on the same CUDA device. Either input supports first-order gradients.
    """
    if torch.version.cuda is None or not (img1.is_cuda and img2.is_cuda):
        raise RuntimeError("fused_ssim_mean requires NVIDIA CUDA tensors")
    return _FusedSSIMMean.apply(img1, img2, torch.is_grad_enabled())
