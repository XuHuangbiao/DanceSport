# DanceSport: A Multi-Modal Video Dataset and Hierarchical Language-Guided Audio-Visual Learning for Long-Term Sports Assessment

This is the official repository for our **DanceSport** dataset and the **H-MLAVL** (*Hierarchical Multidimensional Language-guided Audio-Visual Learning*) framework.

## Environments

- GPU: NVIDIA GeForce RTX 3090
- CUDA: 12.4
- Python: 3.8.19
- PyTorch: 2.4.1+cu124

## Dataset Governance, Splits, and Access

### 1. Publicly Released Files
- **Leakage-Resistant Split JSONs (`DanceSport/`):** Event-disjoint Standard (64/22 events, 950/317 clips), Few-Shot (61/25 events, 625/200 clips), Strict Zero-Shot (60/26 events, 600/200 clips), Participant-Disjoint (229/63 dancers, 950/317 clips), Year-Based Chronological (2018 and 2020--2023 vs. 2024, 69/17 events, 991/276 clips), and video-level reference splits, with verified official WDSF scores (`TQ`, `MM`, `PS`, `CP`, `Total`).
- **Grouping Metadata (`DanceSport/metadata/dancesport_grouping_metadata.csv`):** Per-clip `sample_id`, `event_id` (`EVT_01`--`EVT_86`, one ID per independently held and scored WDSF competition), `source_recording_id` (`REC_01`--`REC_91`), `year`, `competition_type` (`Latin`, `Standard`, `Ten-Dance`), `division` (`Professional`, `Amateur`), `age_group` (`Youth`, `Adult`, `Senior`), `dance_style`, de-identified grouping IDs (`couple_group_id` `C001`--`C149`, `dancer_group_id` `D001`--`D292`), and split assignments across all five protocols.
- **Hierarchical Action Prompt Inventories & Precomputed Text Embeddings (`action-label-*.csv`, `Text_Fea_*.npy`):** Verbatim prompt banks for DanceSport (full 468-prompt bank `action-label-Dance.csv` / `Text_Fea_Dance.npy`, and strict zero-shot 428-prompt bank `action-label-Dance-ZS.csv` / `Text_Fea_Dance_ZS.npy` excluding all 40 unseen-style prompts) and the six public benchmarks (`FS`, `RG`, `LOGO`, `MTL-AQA`, `AQA7`).
- **Camera-Ready Companion Release:** We do **not** host or redistribute raw WDSF broadcast videos or commercial music files; all copyrights in the underlying broadcast footage and music remain with their original rights holders. Official WDSF source video pointers, exact clip timestamps, reproducible trimming scripts, and per-clip action/difficulty tags will be released alongside the camera-ready version.

### 2. Gated DanceSport Assets (Signed Non-Commercial Agreement Required)
To ensure full experimental reproducibility while avoiding redistribution of third-party media and protecting athlete privacy, the following author-created derived assets are distributed **only after signing the non-commercial research agreement**:
- Pre-extracted visual (VST) and audio (AST) clip features (numeric embeddings without raw frames or playable audio, 95 clips/video, keyed to `sample_id`);
- Refined 2D/3D skeleton sequences (HRNet + MotionBERT, verified by three professional dancers);
- Curated textual performance commentary (Qwen2.5-VL, verified by three professional dancers).

**How to Request Access:**
1. Download and sign [`DATA_USAGE_AGREEMENT.md`](DATA_USAGE_AGREEMENT.md).
2. Email the signed PDF from your institutional email address to **huangbiaoxu.chn@gmail.com** with the subject `[DanceSport Dataset Access Request] <Your Name> - <Institution>`.
3. Upon verification, private download credentials for the gated assets will be provided.

### 3. Features for Public Benchmarks
- The features and label files of **Rhythmic Gymnastics** and **Fis-V** can be downloaded from the [GDLT](https://github.com/xuangch/CVPR22_GDLT) repository.
- The features and label files of **FS1000** can be downloaded from the [Skating-Mixer](https://github.com/AndyFrancesco29/Audio-Visual-Figure-Skating) repository.
- The features and label files of **LOGO** can be downloaded from the [UIL-AQA](https://github.com/dx199771/Interpretability-AQA/tree/main) repository.

## Pretrained Text Encoder
Precomputed ViFi-CLIP prompt embeddings (`Text_Fea_Dance.npy`, `Text_Fea_Dance_ZS.npy`, `Text_Fea_FS.npy`, `Text_Fea_RG.npy`) are already included for direct reproduction. If you wish to encode custom action text prompts, download the [ViFi-CLIP](https://github.com/muzairkhattak/ViFi-CLIP) checkpoint and place it in:
```
weights/k400_clip_complete_finetuned_30_epochs.pth
```

## Running

- **DanceSport (Standard Event-Disjoint Split):**
```bash
CUDA_VISIBLE_DEVICES=0 python main.py --video-path ./DanceSport/vst_feature_dancesport --audio-path ./DanceSport/ast_feature_dancesport --train-label-path ./DanceSport/dancesport_train_event_disjoint.json --test-label-path ./DanceSport/dancesport_test_event_disjoint.json --action_list ./action-label-Dance.csv --model-name Total_event_std --action-type Total --lr 4e-4 --epoch 300 --n_query 6 --k_num 25 --lr-decay cos --decay-rate 0.01 --dropout 0.3
```

- **DanceSport (Strict Zero-Shot Event-Disjoint Split, 428 prompts):**
```bash
CUDA_VISIBLE_DEVICES=0 python main.py --video-path ./DanceSport/vst_feature_dancesport --audio-path ./DanceSport/ast_feature_dancesport --train-label-path ./DanceSport/dancesport_train_zeroshot_event_disjoint.json --test-label-path ./DanceSport/dancesport_test_zeroshot_event_disjoint.json --action_list ./action-label-Dance-ZS.csv --n_text_1 121 --n_text_2 40 --n_text_3 44 --model-name Total_event_zs --action-type Total --lr 4e-4 --epoch 300 --n_query 6 --k_num 25 --lr-decay cos --decay-rate 0.01 --dropout 0.3
```

- **Testing with a Saved Checkpoint:**
```bash
CUDA_VISIBLE_DEVICES=0 python main.py --video-path ./DanceSport/vst_feature_dancesport --audio-path ./DanceSport/ast_feature_dancesport --train-label-path ./DanceSport/dancesport_train_event_disjoint.json --test-label-path ./DanceSport/dancesport_test_event_disjoint.json --action_list ./action-label-Dance.csv --action-type Total --n_query 6 --k_num 25 --dropout 0.3 --test --ckpt Total_event_std
```

## License, Ethics, and Takedown Policy
- **Code License:** Source code and scripts in this repository are released under the MIT License ([`LICENSE`](LICENSE)).
- **Dataset License & Ethics:** Derived DanceSport dataset assets are restricted to non-commercial academic research under [`DATA_USAGE_AGREEMENT.md`](DATA_USAGE_AGREEMENT.md). Commercial use, unauthorized redistribution, athlete re-identification, and biometric or identity profiling are strictly prohibited. All source footage originates from publicly televised international WDSF competitions (spanning Youth, Adult, and Senior divisions, including 12 clips from one Youth-division event in the training split), and no non-public personal data were collected directly from athletes.
- **Contact & Takedown Channel:** Rights holders, organizers, or athletes may request prompt removal or correction of any record via [`TAKEDOWN_POLICY.md`](TAKEDOWN_POLICY.md) (email: **huangbiaoxu.chn@gmail.com**).

## Acknowledgements
This repository builds upon [MLAVL (CVPR 2025)](https://github.com/XuHuangbiao/MLAVL). We thank the authors of prior AQA benchmarks for their contributions to the research community.
