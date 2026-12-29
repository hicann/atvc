# ATVC

English | [简体中文](./README.md)

## 🔥 Latest News

- [2025/11] Initial release of the ATVC project.

## 🚀 Overview

ATVC (Ascend C Template for Vector Compute) is a collection of C++ template header files built on Ascend C APIs to help you rapidly develop typical Ascend C Vector operators. It decouples the computation implementation in the Ascend C Vector operator development workflow into customizable modules, and encapsulates low-level common operations such as Kernel data copy-in/copy-out and generic Tiling computation to enable an efficient operator development model. Compared with traditional Ascend C operator development, building Vector operators with ATVC improves development efficiency by 3 to 5 times. You only need to select a matching template and implement the core computation logic to complete Kernel-side operator development. ATVC also provides built-in generic Tiling computation implementations for each template library, eliminating manual Tiling implementation while delivering strong performance and significantly improving operator development efficiency.

## 🔍 Directory Structure

The ATVC source directory structure is as follows:

```text
├── build.sh                            # Project build script
├── cmake                               # Project build scripts directory
├── CMakeLists.txt                      # Build configuration file
├── CONTRIBUTING.md                     # Contribution guide
├── docs                                # Project documentation
├── examples                            # ATVC samples
├── include                             # Common project header files
├── LICENSE                             # License file
├── README.md                           # Project description (Chinese)
├── README_en.md                        # Project description (English)
├── scripts                             # Project utility scripts directory
├── SECURITY.md                         # Security statement
└── test                                # UT test project directory
```

## ⚡️ Quick Start

To quickly get started with this project, refer to [Quick Start](./docs/01_quick_start.md) for a step-by-step tutorial covering environment setup, compilation and execution, and local verification.

- [Environment Preparation](./docs/01_quick_start.md#环境准备): Set up the base environment and third-party dependencies before installing software packages, then install the Community CANN software package and configure environment variables.
- [Source Code Download](./docs/01_quick_start.md#源码下载): Download the source code of this project.
- [Build and Installation](./docs/01_quick_start.md#编译安装): Modify and compile the source code to generate a deployable installation package after the environment is ready.
- [UT Testing](./docs/01_quick_start.md#ut测试可选): Run UT test cases using the build.sh script in the project root directory to quickly verify functionality.
- [Sample Execution and Verification](./docs/01_quick_start.md#样例运行验证): Compile and run basic samples.

## 📖 Documentation

| Document | Description |
|------|------|
| [Quick Start](./docs/01_quick_start.md) | Tutorial for quickly getting started with the project. |
| [Programming Guide](./docs/02_developer_guide.md) | Tutorial on developing operators with ATVC. |

## 📝 Related Information

- [Contribution Guide](CONTRIBUTING.md)
- [Security Statement](SECURITY.md)
- [License](LICENSE)
