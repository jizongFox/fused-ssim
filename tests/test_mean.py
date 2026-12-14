import pytest
import torch
import torch.nn.functional as F

from fused_ssim import fused_ssim_mean


def reference_ssim_mean(img1, img2):
    channels = img1.shape[1]
    offsets = torch.arange(-5, 6, dtype=img1.dtype, device=img1.device)
    gaussian = torch.exp(-offsets.square() / (2 * 1.5**2))
    gaussian = gaussian / gaussian.sum()
    window = gaussian.outer(gaussian).expand(channels, 1, 11, 11).contiguous()

    def blur(img):
        return F.conv2d(img, window, padding=5, groups=channels)

    mu1, mu2 = blur(img1), blur(img2)
    var1 = blur(img1.square()) - mu1.square()
    var2 = blur(img2.square()) - mu2.square()
    cov = blur(img1 * img2) - mu1 * mu2
    c1, c2 = 0.01**2, 0.03**2
    return (
        (2 * mu1 * mu2 + c1)
        * (2 * cov + c2)
        / ((mu1.square() + mu2.square() + c1) * (var1 + var2 + c2))
    ).mean()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
@pytest.mark.parametrize("grad1, grad2", [(True, False), (False, True), (True, True)])
def test_mean_value_and_gradients(grad1, grad2):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        generator = torch.Generator(device="cuda").manual_seed(42)
        img1, img2 = (
            torch.rand(
                (2, 3, 17, 19), device="cuda", generator=generator
            ).requires_grad_(requires_grad)
            for requires_grad in (grad1, grad2)
        )
        actual = fused_ssim_mean(img1, img2)
        expected = reference_ssim_mean(img1.double(), img2.double())
        inputs = tuple(img for img in (img1, img2) if img.requires_grad)
        actual_grads = torch.autograd.grad(-2.75 * actual, inputs)
        expected_grads = torch.autograd.grad(-2.75 * expected, inputs)

    stream.synchronize()
    torch.testing.assert_close(actual.double(), expected, atol=2e-6, rtol=1e-5)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-7, rtol=2e-4)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
@pytest.mark.parametrize("requires_grad", [False, True])
def test_mean_without_gradients(requires_grad):
    generator = torch.Generator(device="cuda").manual_seed(42)
    img1 = torch.rand((2, 3, 17, 19), device="cuda", generator=generator)
    img2 = torch.rand_like(img1)
    img1.requires_grad_(requires_grad)
    img2.requires_grad_(requires_grad)

    with torch.set_grad_enabled(not requires_grad):
        actual = fused_ssim_mean(img1, img2)
        expected = reference_ssim_mean(img1.double(), img2.double())

    assert not actual.requires_grad
    torch.testing.assert_close(actual.double(), expected, atol=2e-6, rtol=1e-5)


def test_mean_rejects_cpu_inputs():
    img = torch.zeros((1, 1, 1, 1), device="cpu")
    with pytest.raises(RuntimeError, match="requires NVIDIA CUDA tensors"):
        fused_ssim_mean(img, img)
