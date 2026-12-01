# PNKX single-frame inference integration

This first integration reads the BEVFusion-format info dictionary and 5-float
point files directly. It is inference-only: it does not evaluate PNKX AP,
train, perform tracking, or accumulate historical sweeps. `MAX_SWEEPS=1`
means the current keyframe only. The SuperPOD dataset and checkpoint have not
yet been tested with this code.

## Data flow and model contract

`tools/test.py` loads the Lyft VoxelRCNN CenterHead config, constructs the
PNKX target config, and builds `PNKXDataset`. Infos are sorted stably by
timestamp, then sampled by `LOAD_INTERVAL`; duplicate tokens are rejected.
Paths in infos are used as-is when absolute and resolved against `DATA_PATH`
when relative. Each BIN is read as float32 `[x,y,z,intensity,lidar_code]`.
The loader constructs `[x,y,z,intensity,timestamp]` with timestamp zero for
the keyframe. The Lyft config selects `[x,y,z,timestamp]`. No ego mask, pose
transform or coordinate shift is applied by default. The point cloud must
already be in the intended ego coordinate system.

The six Lyft class names and their head order are retained in `result.pkl`.
Mapping to PNKX classes and conversion to BEVFusion prediction conventions are
separate future steps. No GT is passed to the model. Recall logs produced by
the generic test script are therefore not a PNKX quality measurement. The
PNKX `evaluation` method explicitly skips AP evaluation.

The target range is `[-75.2,-75.2,-2,75.2,75.2,4]` and voxel size is
`[0.1,0.1,0.15]` from the checked-in Lyft configuration. The existing
`get_target_domain_cfg` uses the model's data processors and used features.
The source Lyft configuration has a 1.7 m coordinate shift; PNKX has none by
default. Validate ground height and checkpoint compatibility before drawing
conclusions; source and target coverage can differ.

## Example command after environment and checkpoint are available

Run from `MS3D/tools`; adjust the three paths to actual files. This has not
been run on SuperPOD. Avoid using the full validation run until a small,
separately prepared info file has passed inspection.

```bash
cd /path/to/MS3D/tools
python test.py \
  --cfg_file cfgs/lyft_models/uda_voxel_rcnn_centerhead.yaml \
  --ckpt /path/to/lyft_voxelrcnn_centerhead.pth \
  --target_dataset pnkx --sweeps 1 --use_tta 0 --batch_size 1 \
  --eval_tag pnkx_single_frame \
  --set DATA_CONFIG_TAR.DATA_PATH /path/to/pnkx_val \
        DATA_CONFIG_TAR.INFO_PATH /path/to/small_infos.pkl
```

The output `result.pkl` is written in the test script's output directory and
contains one entry per input sample, including empty detections. A small infos
file must contain a dictionary with an `infos` list referencing the original
point files; do not alter the validation PKL. Compare tokens and point features
with BEVFusion and inspect model load logs and predicted boxes before scaling.

## Local verification

```bash
python -m unittest discover -s tests -p test_pnkx_data.py -v
```

CPU unit checks cover feature construction, zero timestamp, stable sorting,
sampling, path resolution, and malformed data. A different local PNKX cache
was also read for a sample check; its fifth channel is sweep time rather than
the SuperPOD lidar code. It is not proof of SuperPOD schema compatibility.
