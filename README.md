# PLATO-TTA: Prototype-Guided Pseudo-Labeling and Adaptive Tuning for Multi-Modal Test-Time Adaptation of 3D Segmentation  

This repository is built on [Latte](https://github.com/AronCao49/Latte/)

## Paper

**PLATO-TTA** is a novel multimodal TTA method for 3D semantic segmentation leveraging the native stability in robust prototypes and adaptive tuning of critical teacher-student parameters.

![image-20251216113651430](assets/image-20251216113651430.png)

[PLATO-TTA: Prototype-Guided Pseudo-Labeling and Adaptive Tuning for Multi-Modal Test-Time Adaptation of 3D Segmentation](https://dl.acm.org/doi/10.1145/3746027.3755793)  

Jianxiang Xie, Yao Wu, Yachao Zhang, Xiaopei Zhang, Yuan Xie, and Yanyun Qu.

If you find this code useful for your research, please cite our paper:

```
@inproceedings{xie2025plato,
  title={PLATO-TTA: Prototype-Guided Pseudo-Labeling and Adaptive Tuning for Multi-Modal Test-Time Adaptation of 3D Segmentation},
  author={Xie, Jianxiang and Wu, Yao and Zhang, Yachao and Zhang, Xiaopei and Xie, Yuan and Qu, Yanyun},
  booktitle={Proceedings of the 33rd ACM International Conference on Multimedia},
  pages={2226--2234},
  year={2025}
}
```

## Installation

### Environment

Tested with

* PyTorch 1.9.0
* CUDA 11.1
* Python 3.9

#### create python environment

```bash
conda create --name plato python=3.9
conda activate plato
```

#### install requirements

```bash
# torch & cuda
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 torchaudio==0.9.0 -f https://download.pytorch.org/whl/torch_stable.html

# other packages
pip install tqdm==4.66.4 scikit-image==0.22.0 scikit-learn==1.4.2 attr==0.3.2 IPython==8.18.1 tensorboard==2.16.2 setuptools==59.5.0 open3d==0.18.0 torch-scatter==2.0.9 --no-build-isolation

# install this project
pip install -ve .
```

The `-e` option means that you can edit the code on the fly.

#### sparsehash & torchsparse

we instal these packages following Annotator https://github.com/BIT-DA/Annotator/blob/main/docs/INSTALL.md#step-3-install-necessary-libraries

Make a directory named `torchsparse_dir`

```bash
cd package/
mkdir torchsparse_dir/
```

Unzip the `.zip` files in `package/`

```bash
unzip sparsehash.zip
unzip torchsparse.zip
```

Setup `sparsehash` (Note that `${ROOT}` should be your home path to the `PLATO-TTA` folder)

```bash
cd sparsehash/
./configure --prefix=/${ROOT}/PLATO-TTA/package/torchsparse_dir/sphash/
make
make install
```

Compile `torchsparse`

```bash
cd ..
export CPLUS_INCLUDE_PATH=/${ROOT}/PLATO-TTA/package/torchsparse_dir/sphash/include:$CPLUS_INCLUDE_PATH
pip install ./torchsparse --no-build-isolation
```

It takes a while to build wheels. After successfully building `torchsparse`, you should see the following:

```Shell
Processing ./torchsparse
  Preparing metadata (setup.py) ... done
Building wheels for collected packages: torchsparse
  Building wheel for torchsparse (setup.py) ... done
  Created wheel for torchsparse: filename=torchsparse-2.0.0b0-cp310-cp310-linux_x86_64.whl size=8113060 sha256=aa5442e7d7b4537b7b18580ba5bd32c1fcb4930c3e0e46c811d4d40275e22610
  Stored in directory: /tmp/pip-ephem-wheel-cache-74ng7icc/wheels/51/5d/42/779ce27f2607ea50a81bd455bbb914023ea7f45a54e2174e0f
Successfully built torchsparse
Installing collected packages: torchsparse
Successfully installed torchsparse-2.0.0b0
```

### Dataset Preparation

Please refer to [DATA_PREPARE.md](plato/data/DATA_PREPARE.md) for the data preparation and pre-processing details.

## Source pretrained weights

Download the source domain weights pretrained by Latte：

USA→Singapore  ([checkpoints](https://drive.google.com/drive/folders/1Kfa0uPrgzMbI7AzEZi5f02fUzcAR43fO?usp=sharing))

A2D2→SemanticKITTI ([checkpoints](https://drive.google.com/drive/folders/12fYs8QTKgqtuT2qe3qlyR6tLPfN6SD6D?usp=sharing))

Synthia→SemanticKITTI ([checkpoints](https://drive.google.com/drive/folders/1iQJnTS8QBDw7OmlHuc_pRtmTQGLlQBhy?usp=sharing))

Place them as follows:

```
PLATO-TTA/plato/exp
.
└── models
    └── pretrains
        ├── AS
        │   ├── model_2d_100000.pth
        │   └── model_3d_100000.pth
        ├── SS
        │   ├── model_2d_100000.pth
        │   └── model_3d_100000.pth
        └── US
            ├── model_2d_100000.pth
            └── model_3d_100000.pth
```

You can also create your own pretrained models, first download the pretrained checkpoint ```segformer.b1.512x512.ade.160k.pth``` from [their official repo](https://github.com/NVlabs/SegFormer), and move it to ```plato/models/pretrained/```. Then run the followed command:

```bash
# Taking S-to-S as an example
$ CUDA_VISIBLE_DEVICES=0 python plato/train/train_baseline.py --cfg=configs/synthia_semantic_kitti/baseline.yaml
```

Do note that you need to specify your GPU id in the env variable by using ```CUDA_VISIBLE_DEVICES=0```.

## Test-Time Adaptation Experiments

After updated the paths to corresponding pretrained checkpoints, you can conduct test-time adaptation using the respective config:

- usa_singapore

```bash
PYTHONPATH=$(pwd) CUDA_VISIBLE_DEVICES=1 python plato/tta/tta_all_update.py --cfg=configs/nuscenes/usa_singapore/plato.yaml --ex_tag=plato
```

- a2d2_semantic_kitti

```bash
PYTHONPATH=$(pwd) CUDA_VISIBLE_DEVICES=1 python plato/tta/tta_all_update.py --cfg=configs/a2d2_semantic_kitti/plato.yaml --ex_tag=plato
```

- synthia_semantic_kitti

```bash
PYTHONPATH=$(pwd) CUDA_VISIBLE_DEVICES=1 python plato/tta/tta_all_update.py --cfg=configs/synthia_semantic_kitti/plato.yaml --ex_tag=plato
```

## Acknowledgement

We sincerely thank the pioneers in the field and their open source works:

-  [Latte](https://github.com/AronCao49/Latte/)
- [xMUDA](https://github.com/valeoai/xmuda)
- [torchsparse](https://github.com/mit-han-lab/torchsparse)
- [SPVNAS](https://github.com/mit-han-lab/spvnas)
- [SegFormer](https://github.com/NVlabs/SegFormer) 
