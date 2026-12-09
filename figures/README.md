# Figures

The report's 12 images (one diagram and 11 charts), numbered in reading order. Section numbers refer to the report.

| File | Report section | What it shows |
| --- | --- | --- |
| [`fig01_lora_weight_diagram.png`](fig01_lora_weight_diagram.png) | §2.4 | How the applied LoRA weight is built: B and A are matrix-multiplied, scaled by alpha/r, and added to the frozen W |
| [`fig02_face_sim_vs_step_lr2e-4.png`](fig02_face_sim_vs_step_lr2e-4.png) | §5.1 | Identity fidelity (face similarity) by training step at learning rate 2×10⁻⁴ for ranks 4, 8, 16 and 32 |
| [`fig03_face_sim_vs_step_panels_by_rank.png`](fig03_face_sim_vs_step_panels_by_rank.png) | §5.2.1 | Identity fidelity (face similarity) by training step, one panel per rank, each showing all three learning rates |
| [`fig04_face_sim_at_step500_all_configs.png`](fig04_face_sim_at_step500_all_configs.png) | §5.2.2 | Identity fidelity (face similarity) at training step 500 for all twelve configurations |
| [`fig05_clip_vs_step_by_lr.png`](fig05_clip_vs_step_by_lr.png) | §5.3 | Prompt adherence (CLIP score) by training step, averaged over ranks, one line per learning rate |
| [`fig06_bucket_scores_vs_step_lr2e-4.png`](fig06_bucket_scores_vs_step_lr2e-4.png) | §5.4.1 | Face similarity and CLIP score by bucket and training step at learning rate 2×10⁻⁴, averaged over ranks |
| [`fig07_clip_change_by_bucket.png`](fig07_clip_change_by_bucket.png) | §5.4.2 | Prompt adherence (CLIP score) change from first to last checkpoint, by bucket |
| [`fig08_plateau_scores_by_rank_and_bucket.png`](fig08_plateau_scores_by_rank_and_bucket.png) | §5.4.3 | Plateau face similarity and CLIP score by rank, one line per bucket, at learning rate 2×10⁻⁴, with the highest-identity rank ringed in each bucket |
| [`fig09_clip_vs_face_sim_all_checkpoints.png`](fig09_clip_vs_face_sim_all_checkpoints.png) | §5.5 | Prompt adherence (CLIP score) against identity fidelity (face similarity) for all 98 checkpoints, coloured by learning rate |
| [`fig10_frontier.png`](fig10_frontier.png) | §5.6.1 | Frontier of prompt adherence (CLIP score) against identity fidelity (face similarity) |
| [`fig11_frontier_knee.png`](fig11_frontier_knee.png) | §5.6.2 | Frontier and knee of the checkpoints at or above the face_sim cutoff, with arrows from high to low identity fidelity and the slope of each segment |
| [`fig12_top3_frontier_points_by_bucket.png`](fig12_top3_frontier_points_by_bucket.png) | §5.6.3 | The three highest-identity frontier points by bucket on the trade-off plane |
