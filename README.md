### 1. Environment Setup
- **1.1 Clone the repo**
```
git clone https://github.com/AkaliKong/MiniOneRec.git
cd MiniOneRec
```
- **1.2 Create and activate a conda env**
```
conda create -n MiniOneRec python=3.11 -y
conda activate MiniOneRec
```
- **1.3 Install dependencies**
```
pip install -r requirements.txt
```

### 2. Data Preparation

- **2.1 Download the raw dataset**
  Get it from the official page:
  [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), 
  [Amazon Reviews 2018](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/), 
  [Amazon Reviews 2014](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html).
  Note: The Industrial and Office datasets are included in Amazon 2018; the Amazon 2014 and 2023 versions require slight modifications to our data/amazon18_data_process.py.

- **2.2 Filter and preprocess**
```
bash data/amazon18_data_process.sh 
```

- **2.3 Encode item text to embeddings**
```
bash rq/text2emb/amazon_text2emb.sh
```

### 3. SID Construction


- **3.1 Train RQ-VAE on the embeddings**
```
bash rq/rqvae.sh
```

- **3.2 Generate indices**
```
python rq/generate_indices.sh
```

- **3.3 Convert dataset format**
```
python convert_dataset.sh
```

### 4. SFT
```
bash sft.sh
```

### 5. Recommendation-Oriented RL
> (Optional) For production-scale datasets, considering the cost of reinforcement learning and diminishing marginal returns, you can perform the RL stage using only a relatively small subset on the order of tens of thousands of samples (--sample_train True).
```
bash rl.sh
```

### 6. Offline Evaluation

```
bash evaluate.sh
```
---
## Acknowledgements

- [ReRe](https://github.com/sober-clever/ReRe)
- [LC-Rec](https://github.com/zhengbw0324/LC-Rec)
- [MiniOneRec](https://github.com/AkaliKong/MiniOneRec)

---

