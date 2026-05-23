本项目是一个基于 cmake 和 cuda C++ 、支持 dynamic batching、scheduler、KV Cache 管理和 benchmark 统计的小型 LLM 推理引擎，用来记录矩阵乘和 FlashAttention 的学习代码。区别于[cuda_practice](https://github.com/MrDotZLC/cuda_practice/edit/main/README.md)，本项目系统地记录了不同框架和平台下矩阵乘和 FlashAttention 的逐步优化过程。

# 一、目录介绍：
0. benchmark：kernel调用、内存分配和数据统计
1. include  ：kernel 和工具类的头文件
2. kernels  ：矩阵乘和 FlashAttention 的 kernel 函数
3. results  ：统计表格数据
4. src      ：工具类源文件

# 二、调试/运行环境：
Windows10 64位
Nvidia GTX 1660Ti
Nvidia Driver 560.94
CUDA Toolkit 12.6.2
CMake 4.2.1
vscode 1.106.1
vscode插件：
    C/C++
    C/C++ Extension Pack
    CMake
    Cmake Tools
    Nsight Visual Studio Code Edition
WSL2


# 三、注意事项：
1. 如果不调试，请注释掉debug配置，改配置会显著影响运行耗时。（开debug配置，你的优化结果会让你怀疑人生~.~）
2. debug需要将 build生成的二进制文件绝对路径 填写为 ./vscode/launch.json 文件的 configurations.program 的值。
3. TBD

