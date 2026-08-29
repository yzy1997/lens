# 启动markdown编辑器
Ctrl + K 然后按V

# 启动jwst_rgb_tool.py的命令

## 处理整个目录，先随机抽样 100 张看看效果
python jwst_rgb_tool.py \
  --input /work/yang/54k_cw_candidates \
  --output /work/yang/54k_rgb_preview \
  --random-sample 100 \
  --grid 64 \
  --device auto

## 处理整个目录前 1000 张
python jwst_rgb_tool.py \
  --input /work/yang/54k_cw_candidates \
  --output /work/yang/54k_rgb_preview \
  --max 1000 \
  --device auto

## 处理全部文件
python jwst_rgb_tool.py \
  --input /work/yang/54k_cw_candidates \
  --output /work/yang/54k_rgb_all \
  --max 0 \
  --device auto


## 只处理某一个指定文件
python jwst_rgb_tool.py \
  --file /work/yang/54k_cw_candidates/56_4band.npy \
  --output /work/yang/single_rgb \
  --device auto

## 指定单文件，并同时保存四个 band + RGB 的五联图
python jwst_rgb_tool.py \
  --file /work/yang/54k_cw_candidates/56_4band.npy \
  --output /home/yangz2/code/glaxy_classification/jwst-classification/results \
  --save-panel \
  --device auto

## 走 GPU
python jwst_rgb_tool.py \
  --input /work/yang/54k_cw_candidates \
  --output /work/yang/54k_rgb_preview \
  --max 500 \
  --device gpu


# real_lenses_rgb_tool.py 运行命令

## 先随机抽取64个图片看看效果
python real_lenses_rgb_tool.py \
  --input /work/yang/cosmos-web/real_cowls_lenses \
  --output /home/yangz2/code/glaxy_classification/jwst-classification/results/real_cowls_lenses_rgb_check \
  --random-sample 64 \
  --grid 64 \
  --save-panel

## 处理全部 436 个 real lenses
python real_lenses_rgb_tool.py \
  --input /work/yang/cosmos-web/real_cowls_lenses \
  --output /work/yang/cosmos-web/real_cowls_lenses_rgb_all \
  --max 0

## 手动指定某一个文件
python real_lenses_rgb_tool.py \
  --file /work/yang/cosmos-web/real_cowls_lenses/COSJ100021+023600_4band_stack.npy \
  --output /work/yang/cosmos-web/single_lens_rgb \
  --save-panel

# lens_weak_unet_detector.py运行方式
python lens_weak_unet_detector.py \
  --mode all \
  --npy-dir /work/yang/cosmos-web/real_cowls_lenses \
  --rgb-dir /work/yang/cosmos-web/real_cowls_lenses_rgb_all/rgb \
  --output /home/yangz2/code/glaxy_classification/jwst-classification/results/lens_unet_results_v1 \
  --input-mode both \
  --img-size 256 \
  --epochs 80 \
  --batch-size 8 \
  --pseudo-percentile 96.5 \
  --pred-thr 0.45 \
  --cuda 1 \
  --save-pseudo

  # 启动jwst_sim_supervised_lens_detector_elliptical.py的命令、

  ## mask 监督训练 + 椭圆星系范围内推理
python -u /home/yangz2/code/glaxy_classification/jwst-classification/src/jwst_sim_supervised_lens_detector_geometry_rerank.py \
  --mode all \
  --sim-root /work/yang/jwst-lens-simulate/ml-quick_20251208_123521_date_20251208_123545 \
  --sim-npy-dir /home/yangz2/code/glaxy_classification/jwst-classification/results/clean_positive_mining_v2_noisefilter/clean_npy \
  --sim-rgb-dir /work/yang/jwst-lens-simulate/ml-quick_20251208_123521_date_20251208_123545/jpg_rgb \
  --search-dir /work/yang/54k_cw_candidates \
  --search-rgb-dir /work/yang/54k_rgb_preview/rgb \
  --elliptical-id-file /home/yangz2/code/glaxy_classification/jwst-classification/data/elliptical_ids_by_redshift/elliptical_source_ids.txt \
  --output /home/yangz2/code/glaxy_classification/jwst-classification/results/sim_supervised_lens_clean_positive_v2_noisefilter_retrain_cuda1 \
  --input-mode rgb_arc \
  --mask-kind intermediate_sources_only \
  --mask-panel all_bands_max \
  --sim-input-source npy \
  --include-epochs \
  --mask-percentile 88 \
  --mask-min-value 0.08 \
  --mask-dilate-iter 0 \
  --epochs 50 \
  --batch-size 64 \
  --infer-batch-size 32 \
  --num-workers 8 \
  --rank-by geometry \
  --cuda 1 \
  --amp \
  --save-top-k 500

  ## 只跑 mask 推理：不训练，只加载已有权重
  python -u /home/yangz2/code/glaxy_classification/jwst-classification/src/jwst_sim_supervised_lens_detector_geometry_rerank.py \
  --mode infer \
  --weights /home/yangz2/code/glaxy_classification/jwst-classification/results/sim_supervised_lens_elliptical_geometry/best_sim_lens_multitask.pt \
  --search-dir /work/yang/54k_cw_candidates \
  --search-rgb-dir /work/yang/54k_rgb_preview/rgb \
  --elliptical-id-file /home/yangz2/code/glaxy_classification/jwst-classification/data/elliptical_ids_by_redshift/elliptical_source_ids.txt \
  --output /home/yangz2/code/glaxy_classification/jwst-classification/results/sim_supervised_lens_elliptical_geometry_infer \
  --input-mode rgb_arc \
  --rank-by geometry \
  --cuda 0 \
  --amp \
  --save-top-k 500

  ## 单独检查训练 mask 是否正确
  python -u /home/yangz2/code/glaxy_classification/jwst-classification/src/jwst_sim_supervised_lens_detector_geometry_rerank.py \
  --mode debug_masks \
  --sim-root /work/yang/jwst-lens-simulate/ml-quick_20251208_123521_date_20251208_123545 \
  --output /home/yangz2/code/glaxy_classification/jwst-classification/results/sim_supervised_lens_elliptical_geometry \
  --mask-kind intermediate_sources_only \
  --input-mode rgb_arc \
  --img-size 256

  ## 正式训练 + 只在椭圆星系 ID 范围内检测：
  python -u /home/yangz2/code/glaxy_classification/jwst-classification/src/jwst_sim_supervised_lens_detector_geometry_rerank.py \
  --mode all \
  --sim-root /work/yang/jwst-lens-simulate/ml-quick_20251208_123521_date_20251208_123545 \
  --search-dir /work/yang/54k_cw_candidates \
  --search-rgb-dir /work/yang/54k_rgb_preview/rgb \
  --elliptical-id-file /home/yangz2/code/glaxy_classification/jwst-classification/data/elliptical_ids_by_redshift/elliptical_source_ids.txt \
  --output /home/yangz2/code/glaxy_classification/jwst-classification/results/sim_supervised_lens_elliptical_geometry \
  --input-mode rgb_arc \
  --mask-kind intermediate_sources_only \
  --include-epochs \
  --epochs 50 \
  --batch-size 64 \
  --infer-batch-size 128 \
  --rank-by geometry \
  --cuda 0 \
  --amp \
  --save-top-k 500

  ## 只推理时用：
  python -u /home/yangz2/code/glaxy_classification/jwst-classification/src/jwst_sim_supervised_lens_detector_geometry_rerank.py \
  --mode infer \
  --weights /home/yangz2/code/glaxy_classification/jwst-classification/results/sim_supervised_lens_elliptical_geometry/best_sim_lens_multitask.pt \
  --search-dir /work/yang/54k_cw_candidates \
  --search-rgb-dir /work/yang/54k_rgb_preview/rgb \
  --elliptical-id-file /home/yangz2/code/glaxy_classification/jwst-classification/data/elliptical_ids_by_redshift/elliptical_source_ids.txt \
  --output /home/yangz2/code/glaxy_classification/jwst-classification/results/sim_supervised_lens_elliptical_geometry_infer \
  --input-mode rgb_arc \
  --rank-by geometry \
  --cuda 0 \
  --amp \
  --save-top-k 500


# 推理解决这个把蓝色直线、卫星轨迹、边缘 streak 往后排问题
python -u /home/yangz2/code/glaxy_classification/jwst-classification/src/jwst_sim_supervised_lens_detector_geometry_artifact_filter.py \
  --mode infer \
  --weights /home/yangz2/code/glaxy_classification/jwst-classification/results/sim_supervised_lens_clean_positive_v2_noisefilter_retrain_cuda1/best_sim_lens_multitask.pt \
  --search-dir /work/yang/54k_cw_candidates \
  --search-rgb-dir /work/yang/54k_rgb_preview/rgb \
  --elliptical-id-file /home/yangz2/code/glaxy_classification/jwst-classification/data/elliptical_ids_by_redshift/elliptical_source_ids.txt \
  --output /home/yangz2/code/glaxy_classification/jwst-classification/results/sim_supervised_lens_clean_positive_v2_artifact_filter_infer \
  --input-mode rgb_arc \
  --rank-by geometry \
  --infer-batch-size 32 \
  --num-workers 4 \
  --geometry-outer-ratio 0.38 \
  --geometry-max-good-distance-ratio 0.30 \
  --artifact-border-ratio 0.06 \
  --artifact-elongation-thr 5.5 \
  --artifact-line-length-thr 0.25 \
  --artifact-thinness-thr 0.16 \
  --artifact-edge-overlap-thr 0.10 \
  --cuda 1 \
  --amp \
  --save-top-k 500


# v3 版本：改进 mask 质量 + 添加真实 lens 验证 + 使用 hard negatives
# 改进点：
#   1. mask-percentile 60->88, mask-min-value 0.03->0.08, mask-dilate-iter 1->0 (产生更紧密的 arc mask)
#   2. 添加 --real-lens-dir 监控模型在真实 lens 上的表现
#   3. 添加 --hard-negative-list 使用 hard negatives 减少 false positives

python -u /home/yangz2/code/glaxy_classification/jwst-classification/src/jwst_sim_supervised_lens_detector_v3.py \
  --mode all \
  --sim-root /work/yang/jwst-lens-simulate/ml-quick_20251208_123521_date_20251208_123545 \
  --sim-npy-dir /home/yangz2/code/glaxy_classification/jwst-classification/results/clean_positive_mining_v2_noisefilter/clean_npy \
  --sim-rgb-dir /work/yang/jwst-lens-simulate/ml-quick_20251208_123521_date_20251208_123545/jpg_rgb \
  --search-dir /work/yang/54k_cw_candidates \
  --search-rgb-dir /work/yang/54k_rgb_preview/rgb \
  --elliptical-id-file /home/yangz2/code/glaxy_classification/jwst-classification/data/elliptical_ids_by_redshift/elliptical_source_ids.txt \
  --real-lens-dir /work/yang/cosmos-web/real_cowls_lenses \
  --hard-negative-list /home/yangz2/code/glaxy_classification/jwst-classification/results/hard_negatives_top500_for_training.txt \
  --hard-negative-repeat 3 \
  --output /home/yangz2/code/glaxy_classification/jwst-classification/results/sim_supervised_lens_v3_with_hard_negatives \
  --input-mode rgb_arc \
  --mask-kind intermediate_sources_only \
  --mask-percentile 88 \
  --mask-min-value 0.08 \
  --mask-dilate-iter 0 \
  --include-epochs \
  --epochs 60 \
  --batch-size 64 \
  --infer-batch-size 32 \
  --num-workers 8 \
  --rank-by geometry \
  --cuda 1 \
  --amp \
  --save-top-k 500

# Hard negatives 文件位置：
#   /home/yangz2/code/glaxy_classification/jwst-classification/results/hard_negatives_top500_for_training.txt
#   /home/yangz2/code/glaxy_classification/jwst-classification/results/hard_negatives_recommended.txt
