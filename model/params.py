import local_config
from ovotools import AttrDict

settings = AttrDict(
    max_epochs=100000,
    tensorboard_port=6006,
    device='mps',          # Apple Silicon GPU (use 'cuda:0' for NVIDIA, 'cpu' as fallback)
    findLR=False,
    can_overwrite=True,
)

params = AttrDict(
    data_root = local_config.data_path,
    model_name = 'NN_results/improved_v1',

    data = AttrDict(
        get_points = False,
        class_as_6pt = False,
        batch_size = 4,            # reduced from 12 to fit CPU/low-VRAM GPU
        net_hw = (768, 768),       # was 416 — matches inference_width, big accuracy gain
        rect_margin = 0.3,
        max_std = 0.1,

        # Combined training set: DSBI + AngelinaDataset books + handwritten
        train_list_file_names = [
            r'DSBI/data/train_li2.txt',
            r'AngelinaDataset/train_books.txt',
            (r'AngelinaDataset/train_handwritten.txt', 2),  # 2x oversample (small set)
        ],
        val_list_file_names = {
            'val_dsbi':     [r'DSBI/data/val_li2.txt'],
            'val_angelina': [r'AngelinaDataset/val_books.txt'],
            'test':         [r'DSBI/data/test_li2.txt'],
        },
    ),

    augmentation = AttrDict(
        # Wide range covers both close-up and full-page photos (was only 810-890)
        img_width_range = (512, 1536),
        stretch_limit = 0.15,
        rotate_limit = 7,
        # New augmentations for real-world robustness
        Perspective = True,
        RandomShadow = True,
        GaussNoise = True,
        blur_limit = 5,
        RandomBrightnessContrast = True,
        JpegCompression = True,
        HorizontalFlip = True,
    ),

    model = 'retina',
    model_params = AttrDict(
        num_fpn_layers = 5,
        encoder_params = AttrDict(
            anchor_areas = [34*55/4],
            aspect_ratios = [0.62],
            scale_ratios = [0.75, 1.0, 1.25],  # was [1.] only — now 3 scales per anchor
            iuo_fit_thr = 0,
            iuo_nofit_thr = 0,
        ),
        loss_params = AttrDict(
            class_loss_scale = 1,
        ),
    ),

    optim = 'torch.optim.Adam',
    optim_params = AttrDict(
        lr = 0.0001,
        weight_decay = 1e-4,   # L2 regularisation helps generalisation
    ),

    lr_finder = AttrDict(
        iters_num = 200,
        log_lr_start = -5,
        log_lr_end = -1,
    ),
    lr_scheduler = AttrDict(
        type = 'clr',
    ),
    clr = AttrDict(
        # ignite_tools CLR uses iteration counts (iters per epoch × epochs)
        # 107 batches/epoch × 15 warmup epochs ≈ 1605; × 400 period ≈ 42800
        warmup_iters = 1605,
        min_lr = 5e-6,
        max_lr = 2e-4,
        period_iters = 42800,
        scale_max_lr = 0.95,
        scale_min_lr = 0.95,
    ),
)
