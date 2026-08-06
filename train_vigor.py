import argparse
import ast
import configparser
import os
import random
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, default_collate

from dataloaders.dataloader_vigor_with_depth import VIGORDataset, transform_grd, transform_sat
from models.loss import (
    compute_infonce_loss_match_all_with_scale_select_negatives,
    loss_bev_space,
)
from models.modules import DinoExtractor
from models.utils import weighted_procrustes_2d_with_scale
from models.vigor_matcher import VigorCrossViewMatcher

from tqdm import tqdm

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config.ini"
CHECKPOINT_ROOT = PROJECT_ROOT.parent / "checkpoints"
if str(PROJECT_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT.parent))
from xcvgl.sample_selection import load_sample_selection, panorama_key
RESULTS_ROOT = PROJECT_ROOT.parent / "results"
CITY_METERS_PER_PIXEL = {
    "NewYork": 0.113248,
    "Seattle": 0.100817,
    "SanFrancisco": 0.118141,
    "Chicago": 0.111262,
}
NUM_WORKERS = 4
NUM_EPOCHS = 100
TRAIN_SPLIT = 0.8


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--area', type=str, default='crossarea')
    parser.add_argument('-l', '--learning_rate', type=float, default=1e-4)
    parser.add_argument('-b', '--batch_size', type=int, default=40)
    parser.add_argument('--random_orientation', type=float, default=180)
    parser.add_argument('--loss_grid_size', type=float, default=5.0)
    parser.add_argument('--beta', type=float, default=1.0)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument(
        '--sample-selection', default=None,
        help=('Optional sample_selection.json (or batch manifest.jsonl). For crossarea, '
              'uses cross_area_train for training and cross_area_eval for validation.'),
    )
    parser.add_argument(
        '--eval-sample-selection', default=None,
        help=('Optional sample_selection.json used only for cross_area_eval validation. '
              'Training uses every cross-area training panorama.'),
    )
    parser.add_argument('--epoch_to_resume', type=int, default=0)
    parser.add_argument('--max_depth', type=float, default=35)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--wandb-project', default='loc2')
    parser.add_argument('--wandb-entity', default=None)
    parser.add_argument('--wandb-run-name', default=None)
    parser.add_argument('--wandb-mode', choices=('online', 'offline', 'disabled'), default='online')
    parser.add_argument('--wandb-log-every', type=int, default=20)
    parser.add_argument('--gradient-diagnostics', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--wandb-watch', choices=('none', 'gradients', 'all'), default='none')
    return parser.parse_args()


def load_config():
    config = configparser.ConfigParser()
    if not config.read(CONFIG_PATH):
        raise FileNotFoundError(f'Could not read config file at {CONFIG_PATH}')
    return config


def set_seeds(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(mode=True, warn_only=True)


def resolve_runtime_settings(args, config):
    dataset_root = config.get('VIGOR', 'dataset_root', fallback=config.get('VIGOR', 'scitas_dataset_root'))
    settings = {
        'dataset_root': dataset_root,
        'grid_size_h': config.getint('VIGOR', 'grid_size_h'),
        'ground_image_size': ast.literal_eval(config.get('VIGOR', 'ground_image_size')),
        'sat_bev_res': config.getint('Model', 'sat_bev_res'),
        'num_samples_matches': config.getint('Matching', 'num_samples_matches'),
        'num_virtual_point': config.getint('Loss', 'num_virtual_point'),
    }
    return args, settings


def filter_loc2_queries(dataset, allowed, selection_name):
    """Restrict Loc2's parallel VIGOR query arrays using shared artifact keys."""
    indices = [index for index, path in enumerate(dataset.grd_list) if panorama_key(path) in allowed]
    matched = {panorama_key(dataset.grd_list[index]) for index in indices}
    missing = allowed - matched
    if missing:
        raise ValueError(f'Selection contains {len(missing)} {selection_name} panoramas absent from this dataset; first entries: {sorted(missing)[:3]}')
    if not indices:
        raise ValueError(f'Sample selection left the {selection_name} dataset empty')
    dataset.grd_list = [dataset.grd_list[index] for index in indices]
    dataset.label, dataset.delta = dataset.label[indices], dataset.delta[indices]
    dataset.data_size = len(indices)
    return dataset.data_size


def safe_collate(batch):
    batch = [sample for sample in batch if sample is not None]
    if not batch:
        return None
    return default_collate(batch)


def create_metric_grid(grid_size, resolution, batch_size, device):
    axis = torch.linspace(-grid_size / 2, grid_size / 2, resolution, device=device)
    metric_x, metric_y = torch.meshgrid(axis, axis, indexing='ij')
    metric_coord = torch.stack((metric_x.reshape(-1), metric_y.reshape(-1)), dim=-1)
    return metric_coord.unsqueeze(0).repeat(batch_size, 1, 1)


def create_city_coordinate_lookup(sat_bev_res, device):
    return {
        city: create_metric_grid(640 * meters_per_pixel, sat_bev_res, 1, device)
        for city, meters_per_pixel in CITY_METERS_PER_PIXEL.items()
    }


def create_spherical_grids(ground_image_size, batch_size, device):
    phi = torch.linspace(0, 2 * np.pi, int(ground_image_size[1] / 14), device=device)
    theta = torch.linspace(0, np.pi, int(ground_image_size[0] / 14), device=device)
    theta, phi = torch.meshgrid(theta, phi, indexing='ij')
    theta = theta.unsqueeze(0).unsqueeze(1).repeat(batch_size, 1, 1, 1)
    phi = phi.unsqueeze(0).unsqueeze(1).repeat(batch_size, 1, 1, 1)
    return theta, phi


def depth_to_metric_coordinates(depth_downsampled, theta, phi):
    grd_x = depth_downsampled * torch.sin(theta) * torch.cos(phi)
    grd_y = depth_downsampled * torch.sin(theta) * (-torch.sin(phi))
    grd_z = depth_downsampled * torch.cos(theta)
    metric_coord_grd = torch.cat((grd_x.flatten(2), grd_y.flatten(2), grd_z.flatten(2)), 1).permute(0, 2, 1)
    return metric_coord_grd, metric_coord_grd[:, :, :2]


def build_matching_inputs(depth, grd_feature_shape, cities, city_coords, theta, phi, max_depth):
    batch_size = depth.shape[0]
    metric_coord_sat = torch.cat([city_coords[city] for city in cities], dim=0)
    depth_downsampled = F.interpolate(depth, size=grd_feature_shape, mode='nearest')
    mask = ~(depth_downsampled == max_depth).flatten(1)
    _, bev_coord_grd = depth_to_metric_coordinates(
        depth_downsampled,
        theta[:batch_size],
        phi[:batch_size],
    )
    return metric_coord_sat, bev_coord_grd, mask


def sample_matches(matching_score, num_samples_matches):
    _, _, num_kpts_grd = matching_score.shape
    matches_row = matching_score.flatten(1)
    sampled_matching_idx = torch.multinomial(matches_row, num_samples_matches)
    sat_indices_sampled = torch.div(sampled_matching_idx, num_kpts_grd, rounding_mode='trunc')
    grd_indices_sampled = sampled_matching_idx % num_kpts_grd
    return matches_row, sampled_matching_idx, sat_indices_sampled, grd_indices_sampled


def gather_sampled_matches(
    metric_coord_sat,
    bev_coord_grd,
    matches_row,
    sampled_matching_idx,
    sat_indices_sampled,
    grd_indices_sampled,
):
    batch_size, num_samples = sampled_matching_idx.shape
    batch_idx = torch.arange(batch_size, device=metric_coord_sat.device).view(batch_size, 1).expand(-1, num_samples)
    sat_points = metric_coord_sat[batch_idx, sat_indices_sampled, :]
    grd_points = bev_coord_grd[batch_idx, grd_indices_sampled, :]
    weights = matches_row[batch_idx, sampled_matching_idx]
    return sat_points, grd_points, weights


def extract_features(feature_extractor, grd, sat):
    with torch.no_grad():
        grd_feature = feature_extractor(grd)
        sat_feature = feature_extractor(sat)
    return grd_feature, sat_feature


def build_match_batch(matcher, depth, grd_feature, sat_feature, cities, city_coords, theta, phi,
                      max_depth, num_samples_matches):
    metric_coord_sat, bev_coord_grd, mask = build_matching_inputs(
        depth, grd_feature.shape[-2:], cities, city_coords, theta, phi, max_depth)
    matching_score, matching_score_original = matcher(grd_feature, sat_feature, mask)
    matches_row, sampled_matching_idx, sat_indices_sampled, grd_indices_sampled = sample_matches(
        matching_score, num_samples_matches)
    sat_points, grd_points, weights = gather_sampled_matches(
        metric_coord_sat, bev_coord_grd, matches_row, sampled_matching_idx,
        sat_indices_sampled, grd_indices_sampled)
    return (metric_coord_sat, bev_coord_grd, mask, sat_indices_sampled, grd_indices_sampled,
            sat_points, grd_points, weights, matching_score_original)


def estimate_pose(sat_points, grd_points, weights):
    rotation, translation, scale, _ = weighted_procrustes_2d_with_scale(
        grd_points, sat_points, use_weights=True, use_mask=True, w=weights)
    return rotation, translation, scale


def create_dataloaders(dataset_root, area, batch_size, random_orientation, selection=None, eval_selection=None):
    dataset_kwargs = dict(root=dataset_root, split=area, transform=(transform_grd, transform_sat), random_orientation=random_orientation)
    if selection is not None or eval_selection is not None:
        if area != 'crossarea':
            raise ValueError('Sample selections currently describe the cross-area split only')
        selection_for_eval = selection if selection is not None else eval_selection
        allowed_eval = selection_for_eval.get('cross_area_eval')
        if not allowed_eval:
            raise ValueError('Selection artifact has no cross_area_eval records')
        training_set, validation_set = VIGORDataset(train=True, **dataset_kwargs), VIGORDataset(train=False, **dataset_kwargs)
        if selection is not None:
            allowed_train = selection.get('cross_area_train')
            if not allowed_train:
                raise ValueError('Selection artifact has no cross_area_train records')
            print(f'Filtered training queries to {filter_loc2_queries(training_set, allowed_train, "training")} selected panoramas')
        else:
            print(f'Using all {len(training_set)} cross-area training panoramas')
        print(f'Filtered validation queries to {filter_loc2_queries(validation_set, allowed_eval, "validation")} selected panoramas')
    else:
        dataset = VIGORDataset(train=True, **dataset_kwargs)
        indices = np.arange(len(dataset))
        np.random.shuffle(indices)
        split_idx = int(len(dataset) * TRAIN_SPLIT)
        training_set, validation_set = Subset(dataset, indices[:split_idx]), Subset(dataset, indices[split_idx:])
    train_dataloader = DataLoader(training_set, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS, collate_fn=safe_collate)
    val_dataloader = DataLoader(validation_set, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, collate_fn=safe_collate)
    return train_dataloader, val_dataloader

def build_experiment_label(args, settings):
    return (
        f'vigor_{args.area}'
        f'_ori_{args.random_orientation}'
        f'_matches_{settings["num_samples_matches"]}'
        f'_depth_{args.max_depth}'
        f'_beta_{args.beta}'
        f'_alpha_{args.alpha}'
        f'_bev_{settings["sat_bev_res"]}'
        f'_grid_{args.loss_grid_size}'
        f'_lr_{args.learning_rate}'
        f'_temp_{args.temperature}'
    )


def append_metric(results_dir, filename, epoch, value, header):
    with open(results_dir / filename, 'ab') as handle:
        np.savetxt(handle, [value], fmt='%4f', header=header, comments=f'{epoch}_')


def compute_yaw_errors(rotation_gt, rotation_pred):
    rotation_gt_np = rotation_gt.cpu().numpy()
    rotation_pred_np = rotation_pred.cpu().numpy()
    yaw_errors = []
    for batch_offset in range(rotation_pred.shape[0]):
        yaw_pred = np.degrees(np.arctan2(rotation_pred_np[batch_offset, 1, 0], rotation_pred_np[batch_offset, 0, 0]))
        yaw_gt = np.degrees(np.arctan2(rotation_gt_np[batch_offset, 1, 0], rotation_gt_np[batch_offset, 0, 0]))
        diff = np.abs(yaw_pred - yaw_gt)
        yaw_errors.append(np.min([diff, 360 - diff]))
    return yaw_errors


def _parameter_block(name):
    return name.rsplit('.', 1)[0] if '.' in name else name


def gradient_diagnostics(losses, model):
    """Gradients and conflicts for the localization objectives in this trainer."""
    named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    grad_sets, metrics = {}, {}
    parameters = [parameter for _, parameter in named]
    for loss_name, loss_value in losses.items():
        grads = torch.autograd.grad(loss_value, parameters, retain_graph=True, allow_unused=True)
        grad_sets[loss_name] = grads
        total = sum((grad.detach().square().sum() for grad in grads if grad is not None), torch.zeros((), device=loss_value.device))
        metrics[f'gradient_diagnostics/loss/{loss_name}/global_norm'] = float(total.sqrt().item())
        blocks = {}
        for (name, _), grad in zip(named, grads):
            if grad is not None:
                block = _parameter_block(name)
                blocks[block] = blocks.get(block, torch.zeros((), device=grad.device)) + grad.detach().square().sum()
        for block, squared_norm in blocks.items():
            metrics[f'gradient_diagnostics/loss/{loss_name}/block_norm/{block}'] = float(squared_norm.sqrt().item())
    names = list(grad_sets)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            dot = left_norm = right_norm = torch.zeros((), device=parameters[0].device)
            block_values = {}
            for (name, _), left_grad, right_grad in zip(named, grad_sets[left], grad_sets[right]):
                if left_grad is None or right_grad is None:
                    continue
                term = (left_grad.detach() * right_grad.detach()).sum()
                left_sq, right_sq = left_grad.detach().square().sum(), right_grad.detach().square().sum()
                dot, left_norm, right_norm = dot + term, left_norm + left_sq, right_norm + right_sq
                block = _parameter_block(name)
                values = block_values.setdefault(block, [torch.zeros_like(dot), torch.zeros_like(dot), torch.zeros_like(dot)])
                values[0], values[1], values[2] = values[0] + term, values[1] + left_sq, values[2] + right_sq
            pair = f'{left}__{right}'
            metrics[f'gradient_diagnostics/pair/{pair}/inner_product'] = float(dot.item())
            metrics[f'gradient_diagnostics/pair/{pair}/cosine'] = float((dot / (left_norm * right_norm).sqrt().clamp_min(1e-30)).item())
            for block, (block_dot, block_left, block_right) in block_values.items():
                metrics[f'gradient_diagnostics/pair/{pair}/block/{block}/cosine'] = float((block_dot / (block_left * block_right).sqrt().clamp_min(1e-30)).item())
    return metrics


def parameter_snapshot(model):
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}


def parameter_update_diagnostics(before, model):
    changes, values, counts = {}, {}, {}
    for name, parameter in model.named_parameters():
        if name not in before:
            continue
        block = _parameter_block(name)
        changes[block] = changes.get(block, 0.0) + float((parameter.detach() - before[name]).square().sum().item())
        values[block] = values.get(block, 0.0) + float(before[name].square().sum().item())
        counts[block] = counts.get(block, 0) + parameter.numel()
    metrics = {}
    for block, change in changes.items():
        rms_change = float(np.sqrt(change / counts[block]))
        metrics[f'parameter_updates/{block}/rms_change'] = rms_change
        metrics[f'parameter_updates/{block}/relative_rms_change'] = float(
            rms_change / max(np.sqrt(values[block] / counts[block]), 1e-30)
        )
    return metrics


def train_epoch(
    model,
    feature_extractor,
    dataloader,
    optimizer,
    device,
    args,
    settings,
    city_coords,
    metric_coord4loss,
    theta,
    phi,
    wandb=None,
    epoch=0,
):
    model.train()

    for batch_index, data in tqdm(enumerate(dataloader), total=len(dataloader)):
        if data is None:
            continue

        grd, depth, sat, tgt, rotation_gt, cities, _ = data
        sat_size = sat.shape[-1]

        grd = grd.to(device)
        depth = depth.to(device)
        sat = sat.to(device)
        tgt = tgt.to(device).float()
        rotation_gt = rotation_gt.to(device).float()
        tgt = (tgt / sat_size) * settings['grid_size_h']

        grd_feature, sat_feature = extract_features(feature_extractor, grd, sat)
        (
            metric_coord_sat,
            bev_coord_grd,
            mask,
            sat_indices_sampled,
            grd_indices_sampled,
            sat_points,
            grd_points,
            weights,
            matching_score_original,
        ) = build_match_batch(
            model,
            depth,
            grd_feature,
            sat_feature,
            cities,
            city_coords,
            theta,
            phi,
            args.max_depth,
            settings['num_samples_matches'],
        )

        rotation_pred, translation_pred, scale, = estimate_pose(sat_points, grd_points, weights)
        if translation_pred is None:
            print('Skipping batch: singular transformation matrix')
            continue

        distance_loss = torch.mean(
            loss_bev_space(metric_coord4loss, rotation_gt, tgt, rotation_pred, translation_pred)
        )
        infonce_loss = torch.mean(
            compute_infonce_loss_match_all_with_scale_select_negatives(
                rotation_gt,
                tgt,
                sat_points,
                grd_points,
                torch.ones_like(scale),
                sat_indices_sampled,
                grd_indices_sampled,
                matching_score_original,
                metric_coord_sat,
                bev_coord_grd,
                mask,
                settings['grid_size_h'],
            )
        )
        loss = args.alpha * distance_loss + args.beta * infonce_loss
        global_step = epoch * len(dataloader) + batch_index
        should_log = wandb is not None and global_step % args.wandb_log_every == 0
        # active_losses = {'bev_pose': distance_loss}
        active_losses = {}

        if args.beta != 0:
            active_losses['contrastive'] = args.beta * infonce_loss
        
        if args.alpha != 0:
            active_losses['bev_pose'] = args.alpha * distance_loss

        if should_log and args.gradient_diagnostics:
            diagnostics = gradient_diagnostics(active_losses, model)
            parameter_before = parameter_snapshot(model)
        else:
            diagnostics = {}
            parameter_before = None

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if should_log:
            metrics = {
                'train/global_step': global_step,
                'train/epoch': epoch,
                'train/total_loss': float(loss.detach().item()),
                'train/bev_pose_loss': float(distance_loss.detach().item()),
                'train/contrastive_loss': float(infonce_loss.detach().item()),
                'train/contrastive_weight': args.beta,
                'train/bev_pose_weight': args.alpha,
                'train/learning_rate': optimizer.param_groups[0]['lr'],
                **diagnostics,
            }
            if parameter_before is not None:
                metrics.update(parameter_update_diagnostics(parameter_before, model))
            wandb.log(metrics, step=global_step)
def evaluate(model, feature_extractor, dataloader, device, args, settings, city_coords, theta, phi):
    """Evaluate pose with city-aware meters and the legacy fixed-grid conversion."""
    model.eval()
    translation_physical, translation_fixed_grid, yaw_error = [], [], []
    with torch.no_grad():
        for data in dataloader:
            if data is None:
                continue
            grd, depth, sat, tgt, rotation_gt, cities, resolution = data
            sat_size = sat.shape[-1]
            grd, depth, sat = grd.to(device), depth.to(device), sat.to(device)
            tgt, rotation_gt = tgt.to(device).float(), rotation_gt.to(device).float()
            grd_feature, sat_feature = extract_features(feature_extractor, grd, sat)
            (_, _, _, _, _, sat_points, grd_points, weights, _) = build_match_batch(
                model, depth, grd_feature, sat_feature, cities, city_coords, theta, phi,
                args.max_depth, settings['num_samples_matches'],
            )
            rotation_pred, translation_pred, _ = estimate_pose(sat_points, grd_points, weights)
            if translation_pred is None:
                print('Skipping batch: singular transformation matrix')
                continue
            target_physical = tgt * resolution.to(device).view(-1, 1, 1)
            target_fixed_grid = (tgt / sat_size) * settings['grid_size_h']
            translation_physical.extend(torch.norm(translation_pred - target_physical, dim=-1).view(-1).cpu().tolist())
            translation_fixed_grid.extend(torch.norm(translation_pred - target_fixed_grid, dim=-1).view(-1).cpu().tolist())
            yaw_error.extend(compute_yaw_errors(rotation_gt, rotation_pred))
    if not translation_physical:
        raise RuntimeError('Validation produced no valid samples.')
    return {
        # Same city-aware target conversion as eval_vigor.py.
        'translation_mean_m': float(np.mean(translation_physical)),
        'translation_median_m': float(np.median(translation_physical)),
        # Retained only to quantify the impact of the old fixed-grid convention.
        'translation_fixed_grid_mean_m': float(np.mean(translation_fixed_grid)),
        'translation_fixed_grid_median_m': float(np.median(translation_fixed_grid)),
        'yaw_mean_deg': float(np.mean(yaw_error)),
        'yaw_median_deg': float(np.median(yaw_error)),
    }


def save_metrics(results_dir, epoch, metrics):
    for filename, value, header in [
        ('Mean_distance_error.txt', metrics['translation_mean_m'], 'Validation_set_mean_translation_error_in_meters:'),
        ('Median_distance_error.txt', metrics['translation_median_m'], 'Validation_set_median_translation_error_in_meters:'),
        ('Mean_distance_error_fixed_grid.txt', metrics['translation_fixed_grid_mean_m'], 'Validation_set_mean_translation_error_with_fixed_grid_size_in_meters:'),
        ('Median_distance_error_fixed_grid.txt', metrics['translation_fixed_grid_median_m'], 'Validation_set_median_translation_error_with_fixed_grid_size_in_meters:'),
        ('Mean_orientation_error.txt', metrics['yaw_mean_deg'], 'Validation_set_mean_yaw_error_in_degrees:'),
        ('Median_orientation_error.txt', metrics['yaw_median_deg'], 'Validation_set_median_yaw_error_in_degrees:'),
    ]:
        append_metric(results_dir, filename, epoch, value, header)


def main():
    args = parse_args()
    config = load_config()
    set_seeds(config.getint('RandomSeed', 'seed'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    args, settings = resolve_runtime_settings(args, config)
    if args.sample_selection and args.eval_sample_selection:
        raise ValueError('Use either --sample-selection or --eval-sample-selection, not both')
    selection = load_sample_selection(args.sample_selection) if args.sample_selection else None
    eval_selection = load_sample_selection(args.eval_sample_selection) if args.eval_sample_selection else None
    train_dataloader, val_dataloader = create_dataloaders(
        settings['dataset_root'], args.area, args.batch_size, args.random_orientation,
        selection=selection, eval_selection=eval_selection)
    label = build_experiment_label(args, settings)
    print(f'Experiment label: {label}')
    torch.cuda.empty_cache()
    feature_extractor = DinoExtractor().to(device)
    feature_extractor.eval()
    model = VigorCrossViewMatcher(device, sat_bev_res=settings['sat_bev_res'], embed_dim=1024, temperature=args.temperature).to(device)

    out = f'{args.wandb_run_name}_{label}' if args.wandb_run_name else label

    if args.epoch_to_resume > 0:
        model_path = CHECKPOINT_ROOT / out / str(args.epoch_to_resume - 1) / 'model.pt'
        model.load_state_dict(torch.load(model_path, map_location=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.999))
    city_coords = create_city_coordinate_lookup(settings['sat_bev_res'], device)
    metric_coord4loss = create_metric_grid(args.loss_grid_size, settings['num_virtual_point'], 1, device)
    theta, phi = create_spherical_grids(settings['ground_image_size'], args.batch_size, device)
    out = f'{args.wandb_run_name}_{label}' if args.wandb_run_name else label
    results_dir = RESULTS_ROOT / out
    results_dir.mkdir(parents=True, exist_ok=True)
    wandb = None
    if args.wandb_mode != 'disabled':
        import wandb as wandb_module
        wandb = wandb_module
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=out,
                   mode=args.wandb_mode, dir=str(results_dir), config=vars(args))
        if args.wandb_watch != 'none':
            wandb.watch(model, log=args.wandb_watch, log_freq=args.wandb_log_every, log_graph=False)
    for epoch in range(args.epoch_to_resume, NUM_EPOCHS):
        train_epoch(model, feature_extractor, train_dataloader, optimizer, device, args, settings, city_coords,
                    metric_coord4loss, theta, phi, wandb=wandb, epoch=epoch)
        model_dir = CHECKPOINT_ROOT / out / str(epoch)
        model_dir.mkdir(parents=True, exist_ok=True)
        print(f'save checkpoint at {model_dir}')
        torch.save(model.state_dict(), model_dir / 'model.pt')
        print(f'Epoch {epoch} - Evaluating on validation set...')
        metrics = evaluate(model, feature_extractor, val_dataloader, device, args, settings, city_coords, theta, phi)
        print(f"Mean Translation Error (city-aware): {metrics['translation_mean_m']:.3f} m")
        print(f"Median Translation Error (city-aware): {metrics['translation_median_m']:.3f} m")
        print(f"Mean Translation Error (fixed 71 m grid): {metrics['translation_fixed_grid_mean_m']:.3f} m")
        print(f"Median Translation Error (fixed 71 m grid): {metrics['translation_fixed_grid_median_m']:.3f} m")
        print(f"Mean Yaw Error: {metrics['yaw_mean_deg']:.3f} deg")
        print(f"Median Yaw Error: {metrics['yaw_median_deg']:.3f} deg")
        save_metrics(results_dir, epoch, metrics)
        if wandb is not None:
            wandb.log({'eval/epoch': epoch, **{f'eval/{key}': value for key, value in metrics.items()}}, step=(epoch + 1) * len(train_dataloader))
    if wandb is not None:
        wandb.finish()


if __name__ == '__main__':
    main()
