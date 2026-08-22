# Graph Learning for Cross-Subject, Cross-Population EEG Emotion Decoding and Model-Derived Spatial-Spectral Neural Signatures

**Dongyi He**<sup>1,2</sup>, **Bin Jiang**<sup>1</sup>, **Xiangkai Wang**<sup>1</sup>, **Yun Zhao**<sup>3</sup>, **Gen Li**<sup>4</sup>, **Hongjie Yan**<sup>5</sup>, **Wai Ting Siok**<sup>2</sup>, **Nizhuan Wang**<sup>2</sup>

<sup>1</sup> School of Artificial Intelligence, Chongqing University of Technology, Chongqing 400054, China  
<sup>2</sup> Department of Language Science and Technology, The Hong Kong Polytechnic University, Hung Hom 999077, Hong Kong SAR, China  
<sup>3</sup> School of Smart Health, Chongqing Polytechnic University of Electronic Technology, Chongqing 401331, China  
<sup>4</sup> School of Pharmacy and Bioengineering, Chongqing University of Technology, Chongqing 400054, China  
<sup>5</sup> Affiliated Lianyungang Hospital of Xuzhou Medical University, Lianyungang 222002, China

**Correspondence:** jb20200132@cqut.edu.cn (B. Jiang); wangnizhuan1120@gmail.com (N. Wang)

## Abstract

Electroencephalography (EEG) provides a noninvasive means of capturing emotion-related neural dynamics, yet reliable EEG emotion decoding lacks models that can both generalize to unseen individuals and populations while preserving neural interpretability. To address these challenges, EmoDiPyraTrans is proposed as a development-regularized differential graph Transformer that models temporally ordered relative power spectral density graphs through adaptive graph recurrence, differential attention, and multiscale fusion. The framework was evaluated at three connected levels. First, cross-subject evaluations on SEED, FACED, MAHNOB-HCI, DEAP and DREAMER yielded participant-mean accuracies of $0.928$, $0.645$, $0.714$, $0.617$ and $0.671$, respectively; the model ranked first among the evaluated methods for accuracy and positive-class F1 on all five datasets. Across seven ablation protocols, differential attention was the only component whose removal reduced both metrics in every case, whereas removing maximum mean discrepancy reduced accuracy throughout. Second, DEP-EEG distinguished within- from cross-population positive-versus-neutral decoding. Accuracy was $0.802$ within healthy controls, $0.704$ within participants with depression and $0.591$ under healthy-to-depression transfer. Mixed-population development produced $0.581$ accuracy and the highest positive-class F1 ($0.498$), indicating that greater population diversity alone did not remove the transfer gap. Third, channel- and frequency-resolved analyses on SEED identified a distributed frontal, temporal, central and parietal pattern, an alpha-centred low-to-mid-frequency preference and a six-channel subset that preserved near-full performance. This progression links broad cross-subject validation to an explicit clinical population-shift stress test and then to model-derived candidate spatial-spectral neural signatures. These signatures remain SEED-specific computational hypotheses rather than validated biomarkers or evidence of shared physiology across populations.

## Model Overview

<p align="center">
  <img src="model.png" alt="Overview of EmoDiPyraTrans architecture, training scheme, and temporal rPSD-graph construction." width="100%">
</p>
