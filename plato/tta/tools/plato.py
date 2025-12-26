#!/usr/bin/env python
import os
import pdb

from plato.data.utils.evaluate import Evaluator
from plato.tta.tools.utils import check_protos, consistency_mask, get_source_feat_mask_by_kld, my_validate, sample_level_weight_inner, select_sensitive_params, update_protos
from tqdm import tqdm
# Limite cpu usage if needed
# os.environ['OMP_NUM_THREADS'] = "4"
import argparse
import time
import numpy as np
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data.dataloader import DataLoader
from plato.common.utils.metric_logger import MetricLogger
from plato.common.utils.ema_util import create_ema_model, update_ema_norm, update_ema_all, update_ema_norm_sens
from plato.data.collate import inverse_to_all
from plato.data.utils.all_to_partial import pc2img_logit
from plato.data.utils.tt_validate import tt_validate
import copy

def parse_args():
    parser = argparse.ArgumentParser(description='xMUDA training')
    parser.add_argument(
        '--cfg',
        dest='config_file',
        default='configs/a2d2_semantic_kitti/mmtta.yaml',
        metavar='FILE',
        help='path to config file',
        type=str,
    )
    parser.add_argument(
        'opts',
        help='Modify config options using the command-line',
        default=None,
        nargs=argparse.REMAINDER,
    )
    parser.add_argument(
        '--task',
        help='Specific task name',
        default='SS2MM',
        type=str,
        )
    parser.add_argument(
        '--save_pth',
        help='Path to save visualization',
        default=None,
        type=str,
        )
    args = parser.parse_args()
    return args


def init_metric_logger(metric_list):
    new_metric_list = []
    for metric in metric_list:
        if isinstance(metric, (list, tuple)):
            new_metric_list.extend(metric)
        else:
            new_metric_list.append(metric)
    metric_logger = MetricLogger(delimiter='  ')
    metric_logger.add_meters(new_metric_list)
    return metric_logger

def plato(
    cfg, 
    logger,
    # model related args 
    model_2d: torch.nn.Module,
    model_3d: torch.nn.Module,
    optimizer_2d: torch.optim.Optimizer,
    optimizer_3d: torch.optim.Optimizer,
    scheduler_2d: torch.optim.lr_scheduler,
    scheduler_3d: torch.optim.lr_scheduler,
    train_dataloader_trg: DataLoader,
    checkpoint_data_2d, checkpoint_data_3d,
    checkpointer_2d, checkpointer_3d,
    summary_writer: SummaryWriter,
    # save results
    save_pth=None
) -> Dict[str, Evaluator]:
    
    # Retrieve some training period specs
    start_iteration = 0
    val_period = cfg.VAL.PERIOD
    max_iteration = len(train_dataloader_trg)
    ckpt_period = cfg.TRAIN.CHECKPOINT_PERIOD
    # add metrics
    train_metric_logger = MetricLogger(delimiter='  ')
    val_metric_logger = MetricLogger(delimiter='  ')
    selective_update = cfg.TTA.PLATO.selective_update
    consistency_thresh = cfg.TTA.PLATO.consistency_thresh
    ema_alpha = cfg.TTA.PLATO.ema_alpha
    sensitive_ratio = cfg.TTA.PLATO.sensitive_ratio
    
    print("retrived params:")
    print("selective_update:",selective_update)
    print("consistency_thresh:",consistency_thresh)
    print("ema_alpha:",ema_alpha)
    print("sensitive_ratio:",sensitive_ratio)
    print("max_iteration:",max_iteration)
    print("val_period:",val_period)
    print("ckpt_period:",ckpt_period)
    
    model_2d.linear.requires_grad_ = False
    logger.info("Freeze 2D linear")
    if cfg.MODEL_2D.DUAL_HEAD:
        model_2d.linear2.requires_grad_ = False
        logger.info("Freeze 2D linear2")

    model_3d.linear.requires_grad_ = False
    logger.info("Freeze 3D linear")
    if cfg.MODEL_3D.DUAL_HEAD:
        model_3d.linear2.requires_grad_ = False
        logger.info("Freeze 3D linear2")

    # Teacher models configuration
    ema_model_2d, log_modules_2d = create_ema_model(model_2d)
    ema_model_3d, log_modules_3d = create_ema_model(model_3d)
    logger.info("[Teacher Model 2D] - Config: Reset Dropout layer: {}".format(log_modules_2d[0]))
    logger.info("[Teacher Model 3D] - Config: Reset Dropout layer: {}".format(log_modules_3d[0]))
    ema_model_2d.eval()
    ema_model_3d.eval()

    source_model_2d, log_modules_2d = create_ema_model(model_2d)
    source_model_3d, log_modules_3d = create_ema_model(model_3d)
    source_model_2d.eval()
    source_model_3d.eval()

    prev_state_dict_2d = copy.deepcopy(model_2d.state_dict())
    prev_state_dict_3d = copy.deepcopy(model_3d.state_dict())
    origin_state_dict_2d = copy.deepcopy(model_2d.state_dict())
    origin_state_dict_3d = copy.deepcopy(model_3d.state_dict())

    increase_history_2d_pos = {key: torch.zeros_like(val) for key, val in prev_state_dict_2d.items()}
    increase_history_2d_neg = {key: torch.zeros_like(val) for key, val in prev_state_dict_2d.items()}

    increase_history_3d_pos = {key: torch.zeros_like(val) for key, val in prev_state_dict_3d.items()}
    increase_history_3d_neg = {key: torch.zeros_like(val) for key, val in prev_state_dict_3d.items()}

    # ---------------------------------------------------------------------------- #
    # Train
    # ---------------------------------------------------------------------------- #
    logger.info('Start training from iteration {}'.format(start_iteration))

    # add metrics
    # create evaluators
    class_names = train_dataloader_trg.dataset.class_names
    evaluator_tea_2d = Evaluator(class_names)
    evaluator_tea_3d = Evaluator(class_names) if model_3d else None
    evaluator_tea_ensemble = Evaluator(class_names) if model_3d else None
    evaluator_tea_weight_ensemble = Evaluator(class_names) if model_3d else None

    evaluator_stu_2d = Evaluator(class_names)
    evaluator_stu_3d = Evaluator(class_names) if model_3d else None
    evaluator_stu_ensemble = Evaluator(class_names) if model_3d else None
    evaluator_stu_weight_ensemble = Evaluator(class_names) if model_3d else None
    evaluator_dict = {
        "2D": evaluator_tea_2d,
        "3D": evaluator_tea_3d,
        "2D+3D": evaluator_tea_ensemble,
        "teaw2D+3D": evaluator_tea_weight_ensemble,

        "stu2D": evaluator_stu_2d,
        "stu3D": evaluator_stu_3d,
        "stu2D+3D": evaluator_stu_ensemble,
        "stuw2D+3D": evaluator_stu_weight_ensemble,
        }

    source_protos_dict_2d = []
    source_protos_dict_3d = []
    for i in range(len(class_names)):
        source_protos_dict_2d.append({
            'mean':None,
            'cov':None,
            'n_samples':0
        })

        source_protos_dict_3d.append({
            'mean':None,
            'cov':None,
            'n_samples':0
        })

    built = False

    def setup_train():
        train_metric_logger.reset()

    def setup_validate():
        val_metric_logger.reset()

    if cfg.TRAIN.CLASS_WEIGHTS:
        class_weights = torch.tensor(cfg.TRAIN.CLASS_WEIGHTS).cuda()
    else:
        class_weights = None

    setup_train()
    end = time.time()

    for iteration, data_batch_trg in enumerate(tqdm(train_dataloader_trg, desc="Training Progress")):
        # fetch data_batches for source & target
        # copy data from cpu to gpu
        if 'SPVCNN' in cfg.MODEL_3D.TYPE:
            data_batch_trg['lidar'] = data_batch_trg['lidar'].cuda()
        else:
            raise NotImplementedError('The requested network {} is not supported for now.'.format(cfg.MODEL_3D.TYPE))
        # For partial FOV
        if 'pc2img_idx' in data_batch_trg.keys():
            pc2img_idx_trg = [idx.cuda() for idx in data_batch_trg['pc2img_idx']]
        # copy seg_label & image
        data_batch_trg['img'] = data_batch_trg['img'].cuda()

        optimizer_2d.zero_grad()
        optimizer_3d.zero_grad()

        # ---------------------------------------------------------------------------- #
        # One-pass inference
        # ---------------------------------------------------------------------------- #
        with torch.no_grad():
            setup_validate()

            source_preds_2d = source_model_2d.inference(data_batch_trg,return_feats = True)
            # source_preds_2d = source_model_2d.inference(data_batch_trg)
            all_source_preds_3d = source_model_3d(data_batch_trg)
            source_logit_2d = source_preds_2d['seg_logit']
            all_source_logit_3d = inverse_to_all(all_source_preds_3d['seg_logit'],
                                        data_batch_trg) if cfg.MODEL_3D.TYPE.upper() == "SPVCNN" \
                        else all_source_preds_3d['seg_logit']
            
            # ema_logit_3d = pc2img_logit(all_ema_logit_3d, pc2img_idx_trg)
            pc2img_mask,source_logit_3d = pc2img_logit(all_source_logit_3d, pc2img_idx_trg,return_mask=True)

            source_pred_label_voxel_2d = source_logit_2d.argmax(1)
            source_pred_label_voxel_3d = source_logit_3d.argmax(1)
            source_probs_2d = F.softmax(source_logit_2d, dim=1)
            source_probs_3d = F.softmax(source_logit_3d, dim=1)
            pred_label_ensemble = (source_probs_2d + source_probs_3d).argmax(1)
            
            inverse_to_all_mask = torch.tensor(np.concatenate(data_batch_trg['inverse_map']))
            fov_feats_3d_mask = inverse_to_all_mask[pc2img_mask]

            feats_2d = source_preds_2d['feats'].cpu()
            del source_preds_2d['feats']
            torch.cuda.empty_cache()

            feats_3d = all_source_preds_3d['feats'].cpu()[fov_feats_3d_mask]
            del all_source_preds_3d['feats']
            torch.cuda.empty_cache()

            sf_mask_2d = torch.ones(len(source_logit_2d),dtype=bool)
            sf_mask_3d = torch.ones(len(source_logit_3d),dtype=bool)

            if built:
                sf_mask_2d,sf_mask_3d = get_source_feat_mask_by_kld(source_logit_2d,source_logit_3d)
            
            update_protos(source_protos_dict_2d,feats_2d[sf_mask_2d],pred_label_ensemble[sf_mask_2d],cfg.MODEL_2D.NUM_CLASSES)

            update_protos(source_protos_dict_3d,feats_3d[sf_mask_3d],pred_label_ensemble[sf_mask_3d],cfg.MODEL_3D.NUM_CLASSES)


            ema_preds_2d = ema_model_2d.inference(data_batch_trg)
            all_ema_preds_3d = ema_model_3d(data_batch_trg)
            ema_logit_2d = ema_preds_2d['seg_logit']
            all_ema_logit_3d = inverse_to_all(all_ema_preds_3d['seg_logit'],
                                        data_batch_trg) if cfg.MODEL_3D.TYPE.upper() == "SPVCNN" \
                        else all_ema_preds_3d['seg_logit']
            pc2img_mask,ema_logit_3d = pc2img_logit(all_ema_logit_3d, pc2img_idx_trg,return_mask=True)

        
            # inference
            # record original prediction results
            val_pred_2d = {'seg_logit': ema_logit_2d}
            val_pred_3d = {'seg_logit': ema_logit_3d, 'all_seg_logit': all_ema_logit_3d}
            start_time_val = time.time()
            save_dict = None
            evaluator_dict = tt_validate(cfg,
                                        data_batch_trg,
                                        val_pred_2d,
                                        val_pred_3d,
                                        evaluator_dict,
                                        val_metric_logger,
                                        save_pth=save_pth if iteration >= 500 else None,
                                        # save_pth=save_pth,
                                        save_dict=save_dict)
            epoch_time_val = time.time() - start_time_val
        
        # ---------------------------------------------------------------------------- #
        # log evaluation performance
        # ---------------------------------------------------------------------------- #
        if val_period > 0 and iteration % val_period == 0:
            logger.info('Iteration[{}]-Test {}  total_time: {:.2f}s'.format(
                iteration, val_metric_logger.summary_str, epoch_time_val))

            # summary
            if summary_writer is not None:
                keywords = ('loss', 'acc', 'iou')
                for name, meter in val_metric_logger.meters.items():
                    if all(k not in name for k in keywords):
                        continue
                    summary_writer.add_scalar('val/' + name, meter.avg, global_step=iteration)
        
        # ---------------------------------------------------------------------------- #
        # Train on target
        # ---------------------------------------------------------------------------- #
        loss_2d = []
        loss_3d = []
        preds_2d = model_2d.inference(data_batch_trg,return_feats = True)
        preds_3d = model_3d(data_batch_trg)
        ori_logit_2d = preds_2d['seg_logit']
        all_ori_logit_3d = inverse_to_all(preds_3d['seg_logit'],
            data_batch_trg) if cfg.MODEL_3D.TYPE.upper() == "SPVCNN" else preds_3d['seg_logit']
        ori_logit_3d = pc2img_logit(all_ori_logit_3d, pc2img_idx_trg)

        seg_logit_2d = ema_logit_2d
        seg_logit_3d = ema_logit_3d


        with torch.no_grad():

            feat_2d_stu = preds_2d['feats'].cpu()
            del preds_2d['feats']
            torch.cuda.empty_cache()

            feat_3d_stu = preds_3d['feats'].cpu()[fov_feats_3d_mask]
            del preds_3d['feats']
            torch.cuda.empty_cache()
            
            final_weight_2d = torch.ones(len(source_pred_label_voxel_2d)).cuda()
            final_weight_3d = torch.ones(len(source_pred_label_voxel_3d)).cuda()

            if not built:
                built_2d, empty_idx_2d = check_protos(source_protos_dict_2d)
                logger.info(f"iteration:{iteration},empty_idx_2d:{empty_idx_2d}")

                built_3d, empty_idx_3d = check_protos(source_protos_dict_3d)
                logger.info(f"iteration:{iteration},empty_idx_3d:{empty_idx_3d}")

                built = built_2d and built_3d
                
            else:

                # calculate uncertainty

                sample_level_weight_2d = sample_level_weight_inner(source_protos_dict_2d,feat_2d_stu)
                sample_level_weight_3d = sample_level_weight_inner(source_protos_dict_3d,feat_3d_stu)

                sample_weight_2d = sample_level_weight_2d / (sample_level_weight_2d+sample_level_weight_3d)
                sample_weight_3d = sample_level_weight_3d / (sample_level_weight_2d+sample_level_weight_3d)

                final_weight_2d = sample_weight_2d
                final_weight_3d = sample_weight_3d

                final_weight_2d = torch.tensor(final_weight_2d).cuda()
                final_weight_3d = torch.tensor(final_weight_3d).cuda()

        seg_probs_2d = F.softmax(seg_logit_2d, dim=1)
        seg_probs_3d = F.softmax(seg_logit_3d, dim=1)
        ps_probs_xm = (final_weight_2d.unsqueeze(1) * seg_probs_2d + final_weight_3d.unsqueeze(1) * seg_probs_3d)
        ps_label_xm = ps_probs_xm.argmax(1)

        with torch.no_grad():
            my_validate(data_batch_trg,ps_label_xm.cpu(),evaluator_dict['teaw2D+3D'])

            stu_probs_2d = F.softmax(ori_logit_2d, dim=1)
            stu_probs_3d = F.softmax(ori_logit_3d, dim=1)
            stu_pred_2d = stu_probs_2d.argmax(1)
            stu_pred_3d = stu_probs_3d.argmax(1)
            stu_probs_label_ensemble = (stu_probs_2d + stu_probs_3d) / 2
            stu_pred_label_ensemble = stu_probs_label_ensemble.argmax(1)
            stu_pred_label_weight_ensemble = (final_weight_2d.unsqueeze(1) * stu_probs_2d + final_weight_3d.unsqueeze(1) * stu_probs_3d).argmax(1)

            my_validate(data_batch_trg,stu_pred_2d.cpu(),evaluator_dict['stu2D'])
            my_validate(data_batch_trg,stu_pred_3d.cpu(),evaluator_dict['stu3D'])
            my_validate(data_batch_trg,stu_pred_label_ensemble.cpu(),evaluator_dict['stu2D+3D'])
            my_validate(data_batch_trg,stu_pred_label_weight_ensemble.cpu(),evaluator_dict['stuw2D+3D'])

        # loss function part
        pl_loss_trg_2d = F.cross_entropy(ori_logit_2d, ps_label_xm.long().detach(), weight=class_weights)
        pl_loss_trg_3d = F.cross_entropy(ori_logit_3d, ps_label_xm.long().detach(), weight=class_weights)
        
        train_metric_logger.update(
            pl_loss_trg_2d=pl_loss_trg_2d,
            pl_loss_trg_3d=pl_loss_trg_3d
            )
        
        loss_2d.append(pl_loss_trg_2d)
        loss_3d.append(pl_loss_trg_3d)


        # backprob
        (sum(loss_3d) + sum(loss_2d)).backward()

        selected_params_2d,selected_layers_2d = select_sensitive_params(model_2d,sensitive_ratio)
        selected_params_3d,selected_layers_3d = select_sensitive_params(model_3d,sensitive_ratio)

        optimizer_2d.step()
        optimizer_3d.step()
        scheduler_2d.step()
        scheduler_3d.step()
        optimizer_2d.zero_grad()
        optimizer_3d.zero_grad()
        

        # only update important parameters
        if selective_update:
            with torch.no_grad():
                cur_state_dict_2d = model_2d.state_dict()
                cur_state_dict_3d = model_3d.state_dict()
                update_diff_2d = {key: cur_state_dict_2d[key] - prev_state_dict_2d[key] for key in cur_state_dict_2d}
                update_diff_3d = {key: cur_state_dict_3d[key] - prev_state_dict_3d[key] for key in cur_state_dict_3d}

                mask_2d = consistency_mask(increase_history_2d_pos,increase_history_2d_neg, update_diff_2d,iteration,consistency_thresh)
                mask_3d = consistency_mask(increase_history_3d_pos,increase_history_3d_neg, update_diff_3d,iteration,consistency_thresh)

                for key in cur_state_dict_2d:
                    if 'norm' in key:
                        continue
                    # cur_state_dict_2d[key] = torch.where(mask_2d[key], cur_state_dict_2d[key],origin_state_dict_2d[key])
                    cur_state_dict_2d[key] = torch.where(mask_2d[key], cur_state_dict_2d[key],prev_state_dict_2d[key])

                for key in cur_state_dict_3d:
                    if 'norm' in key:
                        continue
                    # cur_state_dict_3d[key] = torch.where(mask_3d[key], cur_state_dict_3d[key], origin_state_dict_3d[key])
                    cur_state_dict_3d[key] = torch.where(mask_3d[key], cur_state_dict_3d[key], prev_state_dict_3d[key])

                prev_state_dict_2d = copy.deepcopy(cur_state_dict_2d)
                prev_state_dict_3d = copy.deepcopy(cur_state_dict_3d)
                
                model_2d.load_state_dict(cur_state_dict_2d)
                model_3d.load_state_dict(cur_state_dict_3d)

        # update teacher models with EMA

        if cfg.TRAIN.UPDATE_PARAMS.lower() == "norm":
            ema_model_2d = update_ema_norm(ema_model_2d, model_2d, ema_alpha)
            ema_model_3d = update_ema_norm(ema_model_3d, model_3d, ema_alpha)
        elif cfg.TRAIN.UPDATE_PARAMS.lower() == "all":
            ema_model_2d = update_ema_all(ema_model_2d, model_2d, ema_alpha)
            ema_model_3d = update_ema_all(ema_model_3d, model_3d, ema_alpha)
        elif cfg.TRAIN.UPDATE_PARAMS.lower() == "norm_sens":
            ema_model_2d = update_ema_norm_sens(ema_model_2d, model_2d,selected_layers_2d, ema_alpha)
            ema_model_3d = update_ema_norm_sens(ema_model_3d, model_3d,selected_layers_3d, ema_alpha)
        else:
            raise IndexError("Required update params has not been defined yet: {}".format(cfg.TRAIN.UPDATE_PARAMS))


        batch_time = time.time() - end
        train_metric_logger.update(time=batch_time)
        torch.cuda.empty_cache()

        # log
        if iteration == 0 or (cfg.TRAIN.LOG_PERIOD > 0 and iteration % cfg.TRAIN.LOG_PERIOD == 0):
            logger.info(
                train_metric_logger.delimiter.join(
                    [
                        'iter: {iter:4d}',
                        '{meters}',
                        'lr: {lr:.2e}',
                        'Cur mem: {cur_mem} GB',
                        'Max mem: {max_mem} GB'
                    ]
                ).format(
                    iter=iteration,
                    meters=str(train_metric_logger),
                    lr=optimizer_2d.param_groups[0]['lr'],
                    cur_mem=torch.cuda.memory_allocated() / (1024.0**3 ),
                    max_mem=torch.cuda.max_memory_allocated() / (1024.0**3 ),
                )
            )

        # summary
        if summary_writer is not None and cfg.TRAIN.SUMMARY_PERIOD > 0 and iteration % cfg.TRAIN.SUMMARY_PERIOD == 0:
            keywords = ('loss', 'acc', 'iou', 'ety')
            for name, meter in train_metric_logger.meters.items():
                if all(k not in name for k in keywords):
                    continue
                summary_writer.add_scalar('train/' + name, meter.avg, global_step=iteration)

        # checkpoint
        if (ckpt_period > 0 and iteration > 0 and iteration % ckpt_period == 0) or (iteration + 1 >= max_iteration):
            checkpoint_data_2d['iteration'] = iteration
            # checkpoint_data_2d[best_metric_name] = best_metric['2d']
            checkpointer_2d.save('model_2d_{:06d}'.format(iteration), **checkpoint_data_2d)
            checkpoint_data_3d['iteration'] = iteration
            # checkpoint_data_3d[best_metric_name] = best_metric['3d']
            checkpointer_3d.save('model_3d_{:06d}'.format(iteration), **checkpoint_data_3d)
        end = time.time()
        
        if iteration > 0 and iteration % cfg.TRAIN.TTA_EVAL_PERIOD == 0:
        # if iteration % cfg.TRAIN.TTA_EVAL_PERIOD == 0:
            logger.info('-'*65)
            logger.info('Evaluation Results')
            logger.info('-'*65)
            for modality, evaluator in evaluator_dict.items():
                logger.info('{} overall accuracy={:.2f}%'.format(modality, 100.0 * evaluator.overall_acc))
                logger.info('{} overall IOU={:.2f}'.format(modality, 100.0 * evaluator.overall_iou))
                logger.info('{} class-wise segmentation accuracy and IoU.\n{}'.format(modality, evaluator.print_table()))

    return evaluator_dict