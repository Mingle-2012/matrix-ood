# NGFix

These headers come from [NGFix](https://github.com/yuhuifishash/NGFix/tree/9acd987cf1c420069f8fd602c0d4e4aa81053558) at commit `9acd987cf1c420069f8fd602c0d4e4aa81053558`. They provide bottom-layer construction, NGFix and RFix repair, and quad-heap search. See the accompanying [MIT license](LICENSE).

The vendored subset retains the original FP32 inner product path. Search accepts multiple explicit entries in the same queue. The artifact includes a scalar inner product path for x86-64 builds without AVX-512. Parallel repair takes a shared lock while reading each adjacency row. Construction completes each 100,000-row block before refreshing the default entry.
