#pragma once
#include <torch/extension.h>
#include <cstdio>
#include <tuple>
#include <string>

#ifdef FUSED_SSIM_WITH_CUDA
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fusedssim_mean_forward(
    float C1, float C2, const torch::Tensor& img1, const torch::Tensor& img2,
    bool grad_img1, bool grad_img2
);
#endif

std::tuple<torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor>
fusedssim(
    float C1,
    float C2,
    torch::Tensor &img1,
    torch::Tensor &img2,
    bool train
);

torch::Tensor
fusedssim_backward(
    float C1,
    float C2,
    torch::Tensor &img1,
    torch::Tensor &img2,
    torch::Tensor &dL_dmap,
    torch::Tensor &dm_dmu1,
    torch::Tensor &dm_dsigma1_sq,
    torch::Tensor &dm_dsigma12
);

torch::Tensor
fusedssim_backward_img2(
    float C1,
    float C2,
    torch::Tensor &img1,
    torch::Tensor &img2,
    torch::Tensor &dL_dmap,
    torch::Tensor &dm_dmu2,
    torch::Tensor &dm_dsigma2_sq,
    torch::Tensor &dm_dsigma12
);
