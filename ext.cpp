#include <torch/extension.h>
#include "ssim.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fusedssim", &fusedssim);
  m.def("fusedssim_backward", &fusedssim_backward);
  m.def("fusedssim_backward_img2", &fusedssim_backward_img2);
#ifdef FUSED_SSIM_WITH_CUDA
  m.def("fusedssim_mean_forward", &fusedssim_mean_forward);
#endif
}
