<div align="center">

# [AAAI 2027 Oral] Attention Harness: An Intrinsic Dashboard for Monitoring Visual Reasoning

<p>
  Jianmin Chen<sup>1∗</sup>,
  Jiaqi Tang<sup>2∗</sup>,
  Wei Wei<sup>1†</sup>,
  Yuyang Xia<sup>1</sup>,
  Ruizheng Wu<sup>3</sup>,
  Pengguang Chen<sup>3</sup>,
  Jiangbo Lu<sup>3</sup><br>
  Shu Liu<sup>3</sup>,
  Botong Geng<sup>1</sup>,
  Yingying Yan<sup>1</sup>,
  Qianzhou Wang<sup>1</sup>,
  Lei Zhang<sup>1</sup>,
  Qifeng Chen<sup>2</sup>
</p>

<p>
  <sup>1</sup>Northwestern Polytechnical University &nbsp;&nbsp;
  <sup>2</sup>The Hong Kong University of Science and Technology &nbsp;&nbsp;
  <sup>3</sup>SmartMore
</p>

<p><sup>∗</sup> Equal contribution. <sup>†</sup> Corresponding author.</p>

<a href="https://github.com/Ch921-cell/Attention-Harness"><img src="https://img.shields.io/badge/Code-GitHub-111111"></a>
<a href="https://arxiv.org/pdf/2612.47852"><img src="https://img.shields.io/badge/Paper-arXiv%202612.47852-b31b1b?style=flat&logo=arxiv&logoColor=white"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg"></a>

Official repository for **Attention Harness**.

</div>

---

## 📰 News

- [2026.12.30] [Code](https://github.com/Ch921-cell/Attention-Harness) released on GitHub.
- [2026.12.24] 🎉 Attention Harness was selected for an Oral Presentation at AAAI 2027!
- [2026.12.02] 🎉 Attention Harness was accepted by AAAI 2027!

---

## 🔎 Overview

**Attention Harness** is a training-free, inference-time framework that monitors visual attention and selectively guides a fixed multimodal actor without parameter updates. It consists of three core components:

- **Intrinsic Dashboard**: Summarizes temporal and spatial visual attention signals after each reasoning step.
- **Skill Library**: Provides a compact set of structured visual-check interventions for bounded guidance.
- **Intervention History**: Records prior interventions to avoid repetition and inform subsequent reviews.

<p align="center">
  <img src="assets/overview.png" alt="Overview of the Attention Harness framework" width="100%">
</p>

## 🛠️ Installation

```bash
git clone https://github.com/Ch921-cell/Attention-Harness.git
cd Attention-Harness
```

```bash
conda create -n attention-harness python=3.10 -y
conda activate attention-harness
pip install -r requirements.txt
```

## 🤖 Supported Models

Attention Harness is inference-time only and operates directly on fixed off-the-shelf MLLM checkpoints without any training or parameter updates:

| Model | Checkpoint |
|:------|:-----------|
| Qwen3-VL-4B | [Download](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) |
| Qwen3-VL-8B | [Download](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| InternVL3.5-4B | [Download](https://huggingface.co/OpenGVLab/InternVL3_5-4B) |
| InternVL3.5-8B | [Download](https://huggingface.co/OpenGVLab/InternVL3_5-8B) |

## 📊 Evaluation

We use [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) for evaluation.

1. Clone the VLMEvalKit repository and install dependencies:

   ```bash
   git clone https://github.com/open-compass/VLMEvalKit.git
   cd VLMEvalKit
   pip install -e .
   ```

2. Prepare the evaluation datasets according to VLMEvalKit requirements.

3. **Attention Harness Setup**: Point `ATTENTION_HARNESS_ROOT` to this repository:

   ```bash
   export ATTENTION_HARNESS_ROOT="/path/to/Attention-Harness"
   ```

4. Configure the model path and evaluation settings in the VLMEvalKit configuration file.

5. Run the evaluation command:

   ```bash
   python run.py --model <your_model_name> --data <dataset_name>
   ```

---

## 📌 Citation

If you find Attention Harness useful in your research, please cite our paper:

```bibtex
@misc{chen2026attentionharnessintrinsicdashboard,
      title={Attention Harness: An Intrinsic Dashboard for Monitoring Visual Reasoning}, 
      author={Jianmin Chen and Jiaqi Tang and Wei Wei and Yuyang Xia and Ruizheng Wu and Pengguang Chen and Jiangbo Lu and Shu Liu and Botong Geng and Yingying Yan and Qianzhou Wang and Lei Zhang and Qifeng Chen},
      year={2026},
      eprint={2612.47852},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.47852}, 
}
```

## 🤝 Acknowledgements

We thank the authors of [VLMEvalKit](https://github.com/open-compass/VLMEvalKit), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), and [InternVL](https://github.com/OpenGVLab/InternVL) for their open-source contributions.
