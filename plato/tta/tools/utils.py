import math
import pdb
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from scipy.linalg import inv, det
# from cuml.neighbors import NearestNeighbors
from plato.models.losses import entropy_loss, prob_2_entropy



def my_validate(data_batch,pred_label,evaluator):
    seg_label = data_batch['orig_seg_label']
    points_idx = data_batch['orig_points_idx']
    # loop over batch
    left_idx = 0
    for batch_ind in range(len(seg_label)):
        curr_points_idx = points_idx[batch_ind]
        # check if all points have predictions (= all voxels inside receptive field)
        assert np.all(curr_points_idx)
        curr_seg_label = seg_label[batch_ind]
        curr_pc2img_idx = data_batch['pc2img_idx'][batch_ind].cpu().numpy()
        curr_seg_label = curr_seg_label[curr_pc2img_idx]
        right_idx = left_idx + curr_points_idx.sum()
        cur_pred_label = pred_label[left_idx:right_idx]
        # print(pred_label_ensemble.shape, pred_label_ety_ensemble.shape)
        # evaluate
        evaluator.update(cur_pred_label, curr_seg_label)

        left_idx = right_idx

def print_data_batch(data_batch):
    keys = data_batch.keys()
    for key in keys:
        if isinstance(data_batch[key],torch.Tensor):
            print(f'data_batch[{key}]:')
            print(f'data_batch[{key}].shape:',data_batch[key].shape)
        elif isinstance(data_batch[key],list):
            print(f'data_batch[{key}]:')
            print(f'len(data_batch[{key}]):',len(data_batch[key]))
            for i in range(len(data_batch[key])):
                try:
                    print(f'    len(data_batch[{key}][{i}]):',len(data_batch[key][i]))
                    print(f'    data_batch[{key}][{i}][:5]:',data_batch[key][i][:5])
                except:
                    print(f'    data_batch[{key}][{i}]:',data_batch[key][i])
        else:
            print(f'data_batch[{key}]:',data_batch[key])


def update_protos(source_protos_dicts, feats, pred_labels, n_class):
    for i in range(n_class):
        class_mask = pred_labels == i
        class_feats = feats[class_mask]

        # if class_feats.size(0) < 2:
        if class_feats.size(0) == 0:
            continue
        
        # feats norm
        # class_feats_nor = class_feats / class_feats.norm(dim=1, keepdim=True)
        class_feats_nor = class_feats

        n_new = class_feats_nor.size(0)
        
        if source_protos_dicts[i]['mean'] is None:
            source_protos_dicts[i]['mean'] = class_feats_nor.mean(dim=0)
            source_protos_dicts[i]['n_samples'] = n_new
            
        else:
            mu_old = source_protos_dicts[i]['mean']
            n_old = source_protos_dicts[i]['n_samples']

            # new mean
            mu_new = class_feats_nor.mean(dim=0)

            # update mean
            mu_updated = (n_old * mu_old + n_new * mu_new) / (n_old + n_new)
            
            source_protos_dicts[i]['mean'] = mu_updated
            source_protos_dicts[i]['n_samples'] = n_old + n_new


def sample_level_weight_inner(source_protos_dicts,feats):
    protos = []
    for i in range(len(source_protos_dicts)):
        protos.append(source_protos_dicts[i]['mean'])
    protos = torch.stack(protos)

    # pdb.set_trace()
    # feats:[N,96],protos:[C,96]
    similarities = F.cosine_similarity(feats.unsqueeze(1),protos.unsqueeze(0),dim=2)
    similarities_exp = torch.exp(similarities) 
    sample_weights = torch.max(similarities_exp,dim=1)[0] / torch.sum(similarities_exp,dim=1)
    # inners = torch.matmul(feats,protos.T) # [N,96]*[96,16] = [N,16]

    # sample_weights = torch.max(inners,dim=1)[0] / torch.sum(inners,dim=1)

    return sample_weights


def check_protos(source_protos_dict):
    built = True
    empty_idx = []
    for i in range(len(source_protos_dict)):
        if source_protos_dict[i]['n_samples'] == 0:
            built = False
            empty_idx.append(i)
    return built,empty_idx

def get_source_feat_mask_by_kld(logit_2d,logit_3d):

    with torch.no_grad():
        div_2d_3d = F.kl_div(F.log_softmax(F.relu(logit_2d).detach(), dim=1),F.softmax(F.relu(logit_3d).detach(), dim=1),reduction='none').mean(1)
        div_3d_2d = F.kl_div(F.log_softmax(F.relu(logit_3d).detach(), dim=1),F.softmax(F.relu(logit_2d).detach(), dim=1),reduction='none').mean(1)
        mix_div = div_2d_3d + div_3d_2d

        mix_div = mix_div.cpu()

        # pdb.set_trace()
        threshold = torch.quantile(mix_div, 0.5)

        selected_indices = np.arange(len(mix_div))[mix_div <= threshold]

    return selected_indices, selected_indices


def select_sensitive_params(model,percent):
    selected_params=[]
    selected_layers=[]
    grad_sum_per_layer = {}
    for name, param in model.named_parameters():
        if param.grad is not None:  
            assert(name not in grad_sum_per_layer)
            grad_sum_per_layer[name] = param.grad.abs().sum().item()

    sorted_layers = sorted(grad_sum_per_layer.keys(), key=lambda x: grad_sum_per_layer[x], reverse=True)
    k_percent = percent
    num_layers_to_select = int(math.floor(len(sorted_layers) * k_percent))
    for layer_name in sorted_layers[:num_layers_to_select]:
        if layer_name not in selected_layers:
            selected_params.extend([param for name, param in model.named_parameters() if layer_name in name])
            selected_layers.append(layer_name)
    # pdb.set_trace()
    return selected_params,selected_layers



def consistency_mask(increase_history_pos,increase_history_neg,update_diff,iteration,threshold):
    updates = update_diff
    if iteration == 0:
        for key in updates:
            increase_history_pos[key] = (updates[key] > 0).float()
            increase_history_neg[key] = (updates[key] < 0).float()
        # pdb.set_trace()
        return {key: torch.ones_like(val,dtype=bool) for key, val in updates.items()}
    
    mask = {}
    for key in updates:
        positive_consistency = increase_history_pos[key]
        negative_consistency = increase_history_neg[key]
        
        consistency = torch.where(updates[key] > 0, positive_consistency, negative_consistency)
        
        mask[key] = (consistency > threshold)
        mask[key][updates[key] == 0] = False
        
    # for key in updates:
        increase_pos = (updates[key] > 0).float()
        increase_neg = (updates[key] < 0).float()


        increase_history_pos[key] = (increase_history_pos[key] * iteration + increase_pos) / (iteration + 1)
        increase_history_neg[key] = (increase_history_neg[key] * iteration + increase_neg) / (iteration + 1)
        
    return mask
