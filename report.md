# Waste Image Classification with Limited Labels: From Landfill Images to Cross-Dataset Evaluation

**Haoran Mei, Siwei Chen and Boxuan Zha**

AIMS 5701, The Chinese University of Hong Kong

## Abstract

We studied how the supply of labeled landfill images affects waste classification and whether gains on those images carry over to other settings. On five RealWaste classes, a frozen ImageNet-pretrained ResNet-18 outperformed a small convolutional network trained from scratch. Without augmentation, its advantage in test macro-F1 narrowed from 0.261 with 10 images per class to 0.080 with 200. Fine-tuning the last residual stage at the larger budget gave the highest RealWaste score (0.9063), yet the frozen model scored higher on average on TrashNet and TACO. We used RealWaste validation data to choose a single blend of the two models’ weights. Relative to fine-tuning, the 50:50 blend raised four-class macro-F1 from 0.5987 to 0.6512 on TrashNet and from 0.2652 to 0.2957 on TACO. Its five-class RealWaste score fell by 0.0093, just within our prespecified allowance of 0.010. Across the full TACO test set, the blend recognized more glass but also mistook more plastic for glass. Which model to use depends on where the images come from and which sorting errors matter.

## 1. Introduction

A glass bottle at a landfill and a shard on a beach belong to the same material class, but share few visual cues. RealWaste contains photographs of materials collected at a landfill [1]. TrashNet contributors photographed individual items against white posterboard [2], while TACO provides object-level annotations for litter photographed in its surroundings [3]. These datasets let us ask whether collecting more labels in one setting also improves recognition in another.

We first varied the number of labeled images per class and measured the gap between a CNN trained from scratch and a frozen ResNet-18, with and without light augmentation. We then tested whether the model that performed best at the landfill retained its lead on the other two collections. After observing the change in ranking, we chose a blend of frozen and fine-tuned weights on held-out landfill images and examined its effect on glass and plastic errors.

## 2. Data and Experimental Design

### Images, labels and test populations

The five RealWaste classes were food organics, glass, metal, paper and plastic. We stratified the 3,042 images by class and used seed 42 to allocate 2,130 to the training pool, 304 to validation and 608 to testing. For each experimental seed (0, 1 and 2), we drew 200 training images per class, then used the first 50 and the first 10 from the same ordering for the smaller budgets. Within a seed, all models and augmentation conditions used the same lists. Each budget counts original training images.

**Table 1. Test populations.** RealWaste retains 82 food-organics images for its original five-class evaluation. The four shared materials define the cross-dataset comparison.

| Dataset | Glass | Metal | Paper | Plastic | Shared total |
| --- | ---: | ---: | ---: | ---: | ---: |
| RealWaste | 84 | 158 | 100 | 184 | 526 |
| TrashNet | 498 | 409 | 594 | 480 | 1,981 |
| TACO | 204 | 487 | 173 | 1,805 | 2,669 |

TrashNet contributed 1,987 candidate images from the four material folders. We removed both images in each of three pairs with identical pixels but conflicting labels. For TACO, we fixed the mapping from object categories to materials before scoring, excluded ambiguous materials and crowd annotations, and oriented each photograph to match its annotations. We cropped each object to its annotated box and retained boxes measuring at least 32 pixels on each side. This gave 2,669 crops from 1,237 photographs taken indoors and outdoors. We pooled both settings for all TACO results. The task assumes the object has already been located.

### Models, optimization and scoring

The scratch CNN used three convolutional blocks with 32, 64 and 128 channels. Each block applied batch normalization, ReLU and pooling after the convolution. Global average pooling and a five-class linear head completed the network. For ResNet-18 [4], we froze the ImageNet-pretrained backbone and trained a linear head on its 512-dimensional features. Both networks received 224 × 224 RGB images with ImageNet normalization. Training augmentation combined horizontal flips, rotations of up to 15° and brightness scaling by a factor from 0.8 to 1.2. Validation and test preprocessing were deterministic.

We trained with AdamW [5], a batch size of 32 and weight decay of 0.0001. The learning rate was 0.001 for the scratch CNN and 0.01 for the ResNet head. In the fine-tuning experiment, we also updated the last residual stage at 0.0001. Batch-normalization running statistics in ResNet stayed fixed. Training ran for up to 40 epochs and stopped after eight epochs without improvement in validation macro-F1. We retained the checkpoint with the highest validation score.

Macro-F1 gives each class’s F1 score equal weight. For cross-dataset evaluation, we kept examples whose true label was one of the four shared materials. The classifier could still predict any of its five labels, so a glass item classified as food organics counted as a missed glass item. We report means and sample standard deviations over three seeds. Each paired comparison uses the same seed, training subset and test examples.

## 3. Results under Limited Labels

**Table 2. Original RealWaste five-class test macro-F1 (mean ± sample SD).** Two models, three budgets, two augmentation settings and three seeds gave 36 training runs. “Aug.” denotes the training-only transformations described in Section 2.

| Images/class | CNN | CNN + aug. | Frozen | Frozen + aug. |
| --- | ---: | ---: | ---: | ---: |
| 10 | 0.408 ± 0.164 | 0.336 ± 0.112 | 0.668 ± 0.011 | 0.665 ± 0.017 |
| 50 | 0.673 ± 0.041 | 0.598 ± 0.079 | 0.795 ± 0.024 | 0.767 ± 0.005 |
| 200 | 0.769 ± 0.023 | 0.717 ± 0.035 | 0.849 ± 0.005 | 0.841 ± 0.004 |

With 10 training images per class, the frozen classifier reached 0.668 macro-F1, close to the 0.673 achieved by the scratch CNN with 50. The scratch CNN was less consistent across seeds at the smallest budget (SD 0.164 versus 0.011 without augmentation). Both models improved as the budget rose to 200, where their gap without augmentation was 0.080. Because the networks differed in architecture as well as training strategy, the gap cannot be attributed to pretraining alone.

![Learning curves for the two classifiers, each with and without augmentation.](figures/test_macro_f1.png)

*Figure 1. RealWaste test macro-F1 by training budget. Points are means across three seeds. Bars show one sample standard deviation. Each x-axis position is a tested budget.*

Mean macro-F1 fell under augmentation for both models at all three budgets. At 50 images per class, the score fell from 0.673 to 0.598 for the scratch CNN and from 0.795 to 0.767 for the frozen ResNet. We applied the flips, rotations and brightness changes together, so their individual effects remain unknown. The [complete 36-run score table](https://github.com/13-mhr/AIMS5701/blob/65c21987526feba68557cef0857e41ae98ca96b1/results/test_scores.csv) gives per-class F1 for each seed.

## 4. Cross-Dataset Evaluation

For the cross-dataset comparison we needed the same checkpoints on all three test sets. The original weights were unavailable, so we retrained nine frozen models and trained six fine-tuned models. With 200 images per class and no augmentation, the frozen ResNet scored 0.849 in the original experiment and 0.858 in the rerun. We use the rerun as the baseline for the paired fine-tuning comparisons.

**Table 3. Source and external macro-F1 in the extension (mean ± sample SD).** Budgets are images per class. All four-class columns use the same scoring rule. The final row gives the blend selected in Section 5.

| Condition | RealWaste (5) | RealWaste (4) | TrashNet (4) | TACO (4) |
| --- | ---: | ---: | ---: | ---: |
| Frozen · 10 | 0.670 ± 0.008 | 0.628 ± 0.021 | 0.519 ± 0.062 | 0.229 ± 0.035 |
| Frozen · 200 | 0.858 ± 0.011 | 0.832 ± 0.015 | 0.626 ± 0.040 | 0.278 ± 0.058 |
| Frozen · 200 + aug. | 0.835 ± 0.002 | 0.806 ± 0.001 | 0.610 ± 0.042 | 0.252 ± 0.022 |
| Fine-tuned · 200 | 0.906 ± 0.004 | 0.885 ± 0.004 | 0.599 ± 0.015 | 0.265 ± 0.034 |
| Fine-tuned · 200 + aug. | 0.896 ± 0.018 | 0.873 ± 0.022 | 0.593 ± 0.053 | 0.274 ± 0.020 |
| 50:50 blend · 200 | 0.897 ± 0.002 | 0.875 ± 0.002 | 0.651 ± 0.018 | 0.296 ± 0.028 |

At 200 images per class without augmentation, fine-tuning raised RealWaste five-class macro-F1 from 0.8583 to 0.9063. Of the five conditions tested before interpolation, fine-tuning ranked first on RealWaste and the frozen model ranked first on both external datasets. On TACO, however, fine-tuning improved macro-F1 in two seeds (+0.0325 and +0.0107). The loss in the remaining seed (−0.0830) outweighed both gains.

![Cross-dataset four-class macro-F1 for the five training conditions before interpolation.](results/cross/figures/cross_scene.png)

*Figure 2. Four-class macro-F1 for the five training conditions before interpolation. TACO scores pool indoor and outdoor object crops. Error bars show seed-to-seed variation. The lines connect distinct test collections in the order shown.*

### Changes in individual predictions

In the middle row of Figure 3, fine-tuning corrected a metal can top that the frozen model had classified as glass. In the bottom row, it made the opposite change on another metal container. On TACO, fine-tuning correctly identified the two plastic items in the middle row but changed a correct plastic prediction to glass in the bottom row.

![Real external examples grouped by whether fine-tuning corrected or introduced an error.](results/cross/figures/external_cases.png)

*Figure 3. Examples drawn with sampling seed 5701 from predictions made with training seed 0, 200 images per class and no augmentation. Each panel gives the true material and the frozen → fine-tuned predictions. Images are from TrashNet [2] and TACO [3]. The group labels give population counts, not counts of independent photographs.*

Of the 4,650 external items evaluated with seed 0, both models correctly classified 1,459 and both missed 2,061. Fine-tuning corrected 639 errors and introduced 491. These counts give every item equal weight. Table 3 instead averages class F1 scores within each dataset.

## 5. Weight Interpolation and Error Analysis

We adapted the weight interpolation used in WiSE-FT, which combines a zero-shot model with its fine-tuned counterpart [6]. In our experiment, both endpoints had supervised five-class heads. For each seed we paired the frozen and fine-tuned checkpoints trained on 200 images per class without augmentation. We linearly interpolated corresponding weights, including those of the head. A frozen fraction of 0 recovers the fine-tuned model and a fraction of 1 recovers the frozen model. Parameters shared by both checkpoints retain their values throughout.

Using only the 304 RealWaste validation images, we chose the largest frozen fraction whose mean validation macro-F1 across the three seeds was no more than 0.010 below pure fine-tuning. Frozen fractions of 0%, 25%, 50%, 75% and 100% gave mean RealWaste validation scores of 0.8929, 0.8832, 0.8882, 0.8768 and 0.8558, respectively. A 50% fraction was the largest to clear the 0.8829 cutoff. We fixed this fraction for all three seeds before testing the blend.

**Table 4. Prespecified test criteria for the blend.** Changes are blend minus pure fine-tuning, calculated before rounding. The decision rule applies to the three-seed mean.

| Test set | Fine-tuned | Blend | Difference | Criterion | Result |
| --- | ---: | ---: | ---: | ---: | ---: |
| RealWaste (5) | 0.9063 | 0.8969 | −0.0093 | ≥ −0.010 | Met |
| TACO (4) | 0.2652 | 0.2957 | +0.0305 | ≥ +0.020 | Met |
| TrashNet (4) | 0.5987 | 0.6512 | +0.0524 | ≥ 0.000 | Met |

The blend outperformed pure fine-tuning on both external datasets in all three seeds. On RealWaste, the average decline was only 0.0007 inside the allowed margin, and the declines for seeds 0 and 1 each exceeded 0.010. Although only RealWaste validation data determined the mixing fraction, errors we had already seen on TACO prompted the experiment. The external gains should therefore be read as exploratory.

**Table 5. TACO glass and plastic decisions pooled over three seeds.** Each model classified the same 204 glass instances and 1,805 plastic instances three times. Glass precision uses all predictions of glass, including false alarms from other classes.

| Model | Glass recall | Glass → paper | Plastic → glass | Glass precision |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 174/612 (28.4%) | 73/612 (11.9%) | 984/5,415 (18.2%) | 174/1,454 (12.0%) |
| Fine-tuned | 64/612 (10.5%) | 263/612 (43.0%) | 406/5,415 (7.5%) | 64/540 (11.9%) |
| 50:50 blend | 123/612 (20.1%) | 152/612 (24.8%) | 654/5,415 (12.1%) | 123/902 (13.6%) |

Across the three seeds, the blend recognized glass correctly 59 more times and reduced glass-to-paper errors from 43.0% to 24.8%. It also mislabeled plastic as glass 248 more times, raising that error rate from 7.5% to 12.1%. Broken glass accounted for 88 instances from just 14 photographs. Of the resulting 264 predictions, the blend got 15 right and the fine-tuned model got 2 right. Averaging recall over photographs also favored the blend (6.5% versus 1.3%), although both models missed most fragments.

## 6. Discussion and Conclusion

The frozen ResNet had its largest advantage over the scratch CNN when only 10 labeled landfill images per class were available. The gap narrowed as the label budget grew. With 200 images per class, fine-tuning the last residual stage gave the highest RealWaste score. Among the models we evaluated, the 50:50 blend gave the highest mean four-class macro-F1 on both external datasets at a small average cost on RealWaste.

For a sorting decision, glass recall and glass precision tell different parts of the story. The blend recovered nearly twice as much TACO glass as the fine-tuned model, yet only 13.6% of the items it assigned to glass actually belonged there. That level of contamination limits what the higher macro-F1 can tell us about suitability for automated sorting.

We used one stratified RealWaste split. Across the three seeds, the training subset, initialization and training order all varied together. The external collections also differ in their mix of objects, scale, framing and background, making it difficult to isolate the source of the performance drop. A perceptual-hash check flagged a similar pair across RealWaste training and test images. After removing the test image, five-class macro-F1 for the fine-tuned model without augmentation still rounded to 0.906. Other views of the same object could have escaped this check. An independent test would require fresh photographs, particularly of fragments and transparent containers, and a decision rule fixed in advance.

### Reproducibility

The repository README lists the environment and commands, along with the fixed split, predictions, per-seed scores and record of weight selection. Table 2 uses the original 36 runs and Table 3 draws on the later 15 checkpoints. Training and validation for those checkpoints, including feature extraction, took 8.9 minutes in total on a GeForce RTX 3070 Ti Laptop GPU. Weight interpolation used the saved checkpoints without further training. All reported scores come from saved results.

## References

1. S. Single, S. Iranmanesh and R. Raad. RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning. *Information*, 14(12), 633, 2023. [Publisher](https://doi.org/10.3390/info14120633)

2. G. Thung and M. Yang. *TrashNet* dataset and collection notes. [Original dataset repository](https://github.com/garythung/trashnet)

3. P. F. Proença and P. Simões. TACO: Trash Annotations in Context for Litter Detection. arXiv:2003.06975, 2020. [Paper](https://arxiv.org/abs/2003.06975)

4. K. He, X. Zhang, S. Ren and J. Sun. Deep Residual Learning for Image Recognition. *CVPR*, 2016. [Paper](https://arxiv.org/abs/1512.03385)

5. I. Loshchilov and F. Hutter. Decoupled Weight Decay Regularization. *ICLR*, 2019. [Paper](https://arxiv.org/abs/1711.05101)

6. M. Wortsman et al. Robust Fine-Tuning of Zero-Shot Models. *CVPR*, 2022. [Paper](https://arxiv.org/abs/2109.01903)
