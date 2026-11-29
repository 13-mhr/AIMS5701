# Waste Image Classification with Limited Labels

AIMS 5701 · The Chinese University of Hong Kong

Haoran Mei, Siwei Chen and Boxuan Zha

**[Read the final report](report.md) · [Download the submission PDF](report.pdf) · [View the research poster (90 × 161 cm)](poster/AIMS5701_Poster_90x161cm.pdf)**

We study how the number of labeled landfill images affects a scratch-trained CNN and a frozen ImageNet ResNet-18. We then measure how training choices transfer to white-background product images and TACO litter crops from indoor and outdoor settings. A 50:50 blend selected on RealWaste validation data reached 0.8969 five-class macro-F1 on RealWaste and four-class scores of 0.6512 on TrashNet and 0.2957 on TACO.

## Evidence for the report

| Experiment | Records |
| --- | --- |
| Original 36-run label-budget experiment | [Per-run scores](results/test_scores.csv), [condition means and SDs](results/test_summary.csv), [confusion counts](results/test_confusion.json) |
| Data and cross-dataset evaluation | [Fixed source split](splits/split.csv), [nested subsets](splits/subsets.json), [screening rules and hashes](results/cross/protocol.json), [evaluation items](results/cross/manifest.csv), [per-seed scores](results/cross/scores.csv) |
| Matched model comparisons | [Checkpoint identities](results/cross/models.json), [paired differences](results/cross/paired_differences.csv), [example image IDs and predictions](results/cross/case_examples.csv) |
| Weight interpolation and glass errors | [Validation-only selection](results/cross/weight_mix/selection.json), [paired test scores](results/cross/weight_mix/paired_scores.csv), [glass decisions by seed](results/cross/weight_mix/glass_by_seed.csv), [glass subtypes and photo-weighted recall](results/cross/weight_mix/glass_subtypes.csv) |

## Reproducing the experiments

Run commands from the repository root. The extension used Python 3.10.19, PyTorch 2.5.1, CUDA 12.1 and an NVIDIA GeForce RTX 3070 Ti Laptop GPU. Install the matching CUDA build of PyTorch and torchvision for your machine, then install the [pinned dependencies](cross/requirements.txt). Use the same Pillow/JPEG build for the input audit and inference. The recorded extension used Pillow 11.1.0 with JPEG 9.0. Inference checks the decoded image hashes.

### 1. Prepare the inputs

~~~bash
python -m pip install -r cross/requirements.txt
python cross/fetch.py
python cross/prepare.py
~~~

The downloader unpacks the five RealWaste classes referenced by the source split, fetches the external images and retrieves the pretrained weights. Raw images, downloaded archives and training checkpoints are local artifacts. If a required TACO photograph is missing, rerun `python cross/fetch.py` to resume the download before preparing the manifest. The audit fixes the external manifest, removes conflicting duplicates and verifies TACO crop coordinates. External sets are used only for testing.

### 2. Reproduce the cross-dataset and interpolation results

~~~bash
python cross/train.py
python cross/evaluate.py
python cross/analyze.py
python cross/weight_mix.py select
python cross/weight_mix.py evaluate
python cross/mix_results.py
~~~

The first three commands reproduce the 15-checkpoint comparison. The trainer reuses matching original frozen checkpoints if they are present and trains missing conditions. The published extension retrained all nine required frozen baselines and trained six last-stage models. Running the original 36-run experiment first may therefore change the endpoint weights used in this comparison. To reproduce the extension as reported, run it in a fresh checkout before generating the historical checkpoints. The selection stage takes the largest frozen share within 0.010 of the pure fine-tuning validation mean. Running `select` writes a fresh validation decision for the six endpoint checkpoints. The test command verifies those checkpoints and uses the same share for all seeds.

### 3. Reproduce the original 36-run comparison

The committed [split](splits/split.csv) and [subsets](splits/subsets.json) define the training inputs. The following PowerShell loop runs both models at each budget, seed and augmentation setting.

~~~powershell
foreach ($model in 'cnn','resnet') {
    foreach ($budget in 10,50,200) {
        foreach ($seed in 0,1,2) {
            python src/train.py --model $model --seed $seed --images-per-class $budget
            python src/train.py --model $model --seed $seed --images-per-class $budget --augment
        }
    }
}
python src/evaluate.py
python src/plot_results.py
~~~

The historical evaluator expects all 36 checkpoint files directly under `results/`. It regenerates the original score files in place. The original runs used a different software and GPU environment; retraining can change the scores. The 0.849 historical frozen score and the 0.858 retrained frozen score are reported separately.

## Data and attribution

RealWaste was released by Single, Iranmanesh and Raad under CC BY-NC-SA 4.0. TrashNet supplies the white-background examples. TACO supplies the indoor and outdoor photographs and official instance annotations. Its reported scores cover the full set of eligible crops. The final report cites all three sources and identifies the provenance of its figures. [RealWaste](https://github.com/sam-single/realwaste) · [TrashNet](https://github.com/garythung/trashnet) · [TACO](https://github.com/pedropro/TACO)
