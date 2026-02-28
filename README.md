# RESTART: Robust Equation Structure Learning with Adaptive Refinement

[![Paper](https://img.shields.io/badge/OpenReview-ICLR_2026-b31b1b.svg)](https://openreview.net/forum?id=z9TKJhLVKj)

**RESTART** (**R**obust **E**quation **ST**ructure learning with **A**daptive **R**efinemen**T**) is a framework designed to automate scientific discovery through Symbolic Regression (SR). It closes the hypothetico–deductive loop by introducing a principled analysis stage to diagnose and correct structural errors in generated equations. 

RESTART features two core mechanisms:
1. **Short-Term Refinement**: A process that uses boosting to identify unexplained signals and guide a Large Language Model (LLM) toward targeted corrections.
2. **Long-Term Structure Library**: A shared memory module that distills successful equation refinements into reusable mathematical structures and concepts, allowing the system to accumulate scientific knowledge over time.

> **Acknowledgment:** This repository is built upon [LLM-SRBench](https://github.com/deep-symbolic-mathematics/llm-srbench) and integrates [E2E](https://github.com/facebookresearch/symbolicregression) (End-to-End Symbolic Regression) for structure analysis.

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/Liyunlun/RESTART.git
cd RESTART

# 2. Create and activate conda environment
conda create -n restart_env python=3.10
conda activate restart_env

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch local LLM server using vLLM (e.g., Qwen3-8B)
vllm serve Qwen/Qwen3-8B --dtype auto --port 10005

# 5. Run evaluation
python eval.py --dataset bio_pop_growth \
               --searcher_config configs/RESTART_qwen3_8b.yaml \
               --local_llm_port 10005 \
               --num_workers 4
```

## 📄 Citation

If you find this code useful in your research, please consider citing:

```bibtex
@inproceedings{li2026robust,
  title={Robust Equation Structure learning with Adaptive Refinement},
  author={Yunlun Li and Sinno Jialin Pan},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=z9TKJhLVKj}
}
```
