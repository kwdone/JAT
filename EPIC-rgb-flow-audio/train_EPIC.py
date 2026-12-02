import torch.utils
import torch.utils.data
from mmaction.apis import init_recognizer
import torch
import argparse
from tqdm.auto import tqdm   # notebook-aware: live widget bar in Jupyter, text bar in a shell
import os
import os.path as osp
import numpy as np
import torch.nn as nn
import random
from VGGSound.model import AVENet
from VGGSound.test import get_arguments
from dataloader_DG_EPIC import EPICDOMAIN
import torch.nn.functional as F
import copy
import math

# Logging layout -- same as HAC-rgb-flow-audio/train_HAC.py:
#
#   results/JAT/<single|multi>_source/<modalities>/<src>_to_<tgt>_seed<N>[_<tag>].csv
#     # git_commit <sha>
#     # args {...}
#     epoch <i>
#     train, <loss>, <acc>
#     val  , <loss>, <acc>, <ema acc>
#     tgt <domain>, <loss>, <acc>              # every epoch; on by default,
#                                              # --no_log_target_each_epoch skips it
#     prog , <epoch>, <step>, <loss>, <acc>    # --log_every N
#     BestEpoch,<i>,BestLoss,<loss>,BestValAcc,<acc>
#     test <domain>, <loss>, <acc>             # best-val checkpoint, EMA weights
#
#   results/JAT/.../<...>_seed<N>[_<tag>]_stats.csv
#     epoch,<per-epoch mean of every train statistic>,<... _std>
#
# The per-epoch "tgt" lines are the target-domain test accuracy/loss, i.e. the
# same numbers the final "test" lines report, only measured after every epoch
# with the EMA weights of the checkpoint that validation is currently selecting.
# They are diagnostics only: model selection stays on the source validation
# split, exactly as before.
#
# With --no_ema there are no shadow weights: the "ema acc" column repeats the
# student accuracy, selection uses it, and the per-epoch tgt pass plus the final
# test run the student weights (the checkpoint then stores them under the
# *_ema_state_dict keys and records ema_enabled=False).
#
# With --no_modal_adv the modality-adversarial branch (GRL, per-modality
# projectors, modal_disc) is removed from the forward pass, the loss and the
# optimizer, so the *_stats.csv omits L_modal_adv and modacc_* rather than
# logging zeros.
#
# --use_simmmdg adds the SimMMDG feature-splitting regularisers on top of
# whichever adversarial terms are enabled (they are independent losses, nothing
# is replaced). The cross-modal translation module (Eq. 4) is NOT part of this
# default: it is opt-in with --sim_use_trans, because it trains M(M-1) extra
# 2x2048 MLPs and does not bear on the question this flag was added for, namely
# whether splitting the features into specific/shared halves helps.
#
#   feature split   each modality embedding E^m is split in place, exactly as in
#                   the paper: E^m_c (modality-shared) = first half of the
#                   vector, E^m_s (modality-specific) = second half. No new
#                   parameters, nothing is learned to split.
#   fused input     [E^m_s ; E^m_c] per modality, concatenated in the fusion
#                   order, feeding mm_cls and the fusion domain discriminator.
#                   Same total width as before, so the head shapes are unchanged.
#   L_con           Eq. 2, multi-modal supervised contrastive on Proj(E^m_c) over
#                   the M*B batch (positives = same label, any modality). Proj is
#                   only built when sim_con > 0.
#   L_dis           Eq. 3, the paper maximises ||E_s - E_c||^2, so the term added
#                   to the loss is its negative. Added only when sim_dis > 0; the
#                   split geometry (mean squared distance) is logged either way.
#   L_trans         Eq. 4, cross-modal translation MLP_{i->j}(E^i) ~ E^j, one MLP
#                   per ordered pair, averaged over the M(M-1) pairs. Opt-in.
#
#   L = L_fusion + cls_loss*weighted_unimodal + adversary terms
#       + sim_con*L_con + sim_dis*L_dis [+ sim_trans*L_trans]
#
# Paper defaults are used for the hyper-parameters (tau 0.1, lambda_con 3.0,
# lambda_dis 0.7, lambda_trans 0.1, D_P 128, 2x2048 hidden layers).
#
# ABLATIONS. Because the split is static, [E_s ; E_c] is a *permutation* of the
# embedding, so with sim_con = sim_dis = 0 the classifier sees the same features
# in a different column order: the same hypothesis class, but not bit-identical
# to the baseline, because mm_cls's first layer maps its random columns onto
# permuted inputs. That cell therefore measures re-initialisation rather than
# nothing. The informative cells are:
#   --use_simmmdg --sim_dis 0        L_con only
#   --use_simmmdg --sim_con 0        L_dis only
#   --use_simmmdg                    both (the paper, minus translation)
#   (no --use_simmmdg)               baseline
#
# --dann_ramp replaces the constant GRL coefficient of the fusion domain
# discriminator with the DANN schedule lambda(p) = 2/(1+exp(-10p)) - 1, scaled by
# --adv_weight, where p is the fraction of training completed. The per-modality
# domain heads keep their constant --alpha_domain.
#
# --adv_target {fused,shared,specific,both} chooses WHAT the fusion-level domain
# adversary reads, i.e. where the domain-invariance pressure is applied:
#   fused     the whole [E_s ; E_c] fusion (default: the released behaviour)
#   shared    only the concatenated E_c halves
#   specific  only the concatenated E_s halves
#   both      two separate discriminators, one per half; their losses are AVERAGED
#             (summing would give 'both' twice the adversarial pressure of the
#             single-half settings and confound placement with strength)
# With more than one discriminator the per-head terms are logged as
# L_dom_adv_{specific,shared} / domacc_adv_{specific,shared}, while
# L_dom_global / domacc_global always hold the mean over heads, so the stat names
# mean the same thing in every cell.
#
# Placement comparison recipe (the confounds this flag exists to control):
#   --no_modal_adv --domain_adv_loss_local 0 --weight_mode uniform --dann_ramp
#   * the local heads suppress domain signal on both halves in every cell
#   * the modality adversary pushes the whole embedding (including E_s) toward
#     modality invariance, which directly fights L_dis
#   * with the local loss at 0 those heads never train, so weight_mode entropy
#     would derive softmax(H/T) from an untrained head (and its gradient path)
#   * one source domain means num_domains == 1 and no adversary at all
# Nothing in the flags enforces --domain_adv_loss_local 0 / --no_modal_adv; the
# args line in the log records what was actually used.

class StatAcc:
    """Running mean/std of the per-step training statistics."""
    def __init__(self):
        self.rows, self.keys = [], None
    def add(self, stats):
        self.keys = sorted(stats)
        self.rows.append(torch.stack([stats[k].float() for k in self.keys]).cpu())
    def summary(self):
        x = torch.stack(self.rows)
        return self.keys, x.mean(0).tolist(), x.std(0).tolist()


def flatten_grads(grads):
    """Concatenate a tuple of (possibly None) gradient tensors into one flat vector."""
    parts = [g.reshape(-1) for g in grads if g is not None]
    if not parts:
        return None
    return torch.cat(parts)


def grad_conflict_stats(args, loss_cls, adv_terms, path_params, encoder_params,
                        modality_order):
    """Cosine between the classification and each adversarial gradient, per modality.

    --log_grad_cos. This is a HEAD-LEVEL measurement, because in this script it is
    the head that trains: train_one_step computes get_feature (the backbone, which
    holds layer4) under no_grad and detaches it, so the encoder receives no gradient
    from any loss. enc_grad_<m> reports the fraction of layer4 tensors that got any
    gradient, so that stays visible instead of being silently misread.

    Per modality and per adversarial term (modal / local / global):
      cos_<m>            task gradient vs the SUM of the adversarial terms
      cos_<term>_<m>     task gradient vs that single term
      gnorm_cls_<m>      ||g_task|| over the shared coordinates
      gnorm_<term>_<m>   ||g_term|| over the shared coordinates
      enc_grad_<m>       fraction of layer4 tensors with any gradient (0 = frozen)

    The cosine is taken over the coordinates where BOTH gradients are non-zero: the
    unimodal classifier v_cls, for instance, receives no adversarial gradient, and
    including its coordinates would only inflate ||g_task|| and bias the cosine
    toward 0. So the number reported is "over the parameters the two objectives
    actually share", which is where a conflict can exist at all.

    A negative value means the two objectives want opposite updates: GMP's conflict.
    Uses torch.autograd.grad (retain_graph) rather than pooling .grad, so the step
    that follows is identical to a run without this flag.
    """
    device = loss_cls.device if isinstance(loss_cls, torch.Tensor) else torch.device('cpu')
    zero = lambda: torch.zeros((), device=device)
    stats = {}

    def cosine(a, b):
        denom = (a.norm() * b.norm()).clamp_min(1e-12)
        return a.dot(b) / denom

    for m in modality_order:
        path = [p for p in path_params.get(m, []) if p.requires_grad]
        enc = [p for p in encoder_params.get(m, []) if p.requires_grad]

        g_cls = None
        if path:
            g_cls = flatten_grads(torch.autograd.grad(
                loss_cls, path, retain_graph=True, allow_unused=True))

        g_terms = {}
        for term, tensor in adv_terms.items():
            if not path:
                continue
            g_terms[term] = flatten_grads(torch.autograd.grad(
                tensor, path, retain_graph=True, allow_unused=True))

        total = None
        for g in g_terms.values():
            if g is None:
                continue
            total = g if total is None else total + g

        # ONE mask per modality: the coordinates the classifier and the adversary
        # actually contend over. Using the same mask for every term keeps the
        # per-term cosines comparable to each other, which is the point of the
        # table; a per-term mask would put each term on its own coordinate set.
        if g_cls is None or total is None:
            shared = None
        else:
            shared = (g_cls != 0) & (total != 0)
            if not bool(shared.any()):
                shared = None

        if shared is None:
            stats[f'cos_{m}'] = zero()
            stats[f'gnorm_cls_{m}'] = zero()
            stats[f'gnorm_adv_{m}'] = zero()
            for term in g_terms:
                stats[f'cos_{term}_{m}'] = zero()
                stats[f'gnorm_{term}_{m}'] = zero()
        else:
            cls_shared = g_cls[shared]
            stats[f'cos_{m}'] = cosine(cls_shared, total[shared]).detach()
            stats[f'gnorm_cls_{m}'] = cls_shared.norm().detach()
            stats[f'gnorm_adv_{m}'] = total[shared].norm().detach()
            for term, g in g_terms.items():
                if g is None:
                    stats[f'cos_{term}_{m}'] = zero()
                    stats[f'gnorm_{term}_{m}'] = zero()
                else:
                    term_shared = g[shared]
                    stats[f'cos_{term}_{m}'] = cosine(cls_shared, term_shared).detach()
                    stats[f'gnorm_{term}_{m}'] = term_shared.norm().detach()

        if enc:
            e_cls = torch.autograd.grad(loss_cls, enc, retain_graph=True,
                                        allow_unused=True)
            got = sum(1 for a in e_cls if a is not None and bool((a != 0).any()))
            stats[f'enc_grad_{m}'] = torch.as_tensor(
                got / max(len(enc), 1), device=device, dtype=torch.float)
        else:
            stats[f'enc_grad_{m}'] = zero()
    return stats


def train_one_step(clip, flow, spectrogram, labels, domain_labels, args,
                   model_video, model_flow, model_audio, mm_cls, criterion, optim,
                   sim_proj=None, sim_translators=None, progress=None,
                   encoder_params=None, path_params=None):
    labels = labels.cuda()
    domain_labels = domain_labels.cuda()
    if args.use_video:
        clip = clip['imgs'].cuda().squeeze(1)
    if args.use_flow:
        flow = flow['imgs'].cuda().squeeze(1)
    if args.use_audio:
        spectrogram = spectrogram.unsqueeze(1).cuda()

    with torch.no_grad():
        if args.use_video:
            x_slow, x_fast = model_video.module.backbone.get_feature(clip)
            v_feat = (x_slow.detach(), x_fast.detach())
        if args.use_flow:
            f_feat = model_flow.module.backbone.get_feature(flow)
        if args.use_audio:
            a_feat = model_audio.audnet.get_feature(spectrogram)

    embeddings = {}
    unimodal_losses = {}
    unimodal_logits = {}
    if args.use_video:
        if args.use_dsu:
            v_feat = model_video.module.backbone.dsu(v_feat)
        v_feat = model_video.module.backbone.get_predict(v_feat)
        if args.use_dsu:
            v_feat = model_video.module.backbone.dsu(v_feat)
        v_emd = v_norm(model_video.module.backbone.avg_pool(v_feat))
        v_pred = v_cls(v_emd)
        embeddings['v'] = v_emd
        unimodal_losses['v'] = criterion(v_pred, labels)
        unimodal_logits['v'] = v_pred

    if args.use_flow:
        if args.use_dsu:
            f_feat = model_flow.module.backbone.dsu(f_feat)
        f_feat = model_flow.module.backbone.get_predict(f_feat.detach())
        if args.use_dsu:
            f_feat = model_flow.module.backbone.dsu(f_feat)
        f_emd = f_norm(model_flow.module.backbone.avg_pool(f_feat))
        f_pred = f_cls(f_emd)
        embeddings['f'] = f_emd
        unimodal_losses['f'] = criterion(f_pred, labels)
        unimodal_logits['f'] = f_pred

    if args.use_audio:
        if args.use_dsu:
            a_feat = model_audio.audnet.dsu(a_feat)
        a_feat = model_audio.audnet.get_predict(a_feat.detach())
        if args.use_dsu:
            a_feat = model_audio.audnet.dsu(a_feat)
        a_emd = a_norm(model_audio.audnet.avg_pool(a_feat))
        a_pred = a_cls(a_emd)
        embeddings['a'] = a_emd
        unimodal_losses['a'] = criterion(a_pred, labels)
        unimodal_logits['a'] = a_pred

    modality_order = [m for m in ('v', 'a', 'f') if m in embeddings]
    fusion_order = modality_order
    if modality_order == ['a', 'f']:
        # Keep the fusion layout used by validation/test for this pair.
        fusion_order = ['f', 'a']
    if args.use_simmmdg:
        # Split each modality in place, fuse [E_s ; E_c] per modality, and apply
        # modality dropout to the fused blocks (the SimMMDG losses below always
        # use the clean features, never the dropped ones).
        specifics, shareds = {}, {}
        for m in fusion_order:
            specifics[m], shareds[m] = split_specific_shared(embeddings[m])
        fusion_blocks = [torch.cat([specifics[m], shareds[m]], dim=1) for m in fusion_order]
        dropped_fusion = fixed_modality_dropout(fusion_blocks, args.modality_dropout)
        fused_clean = torch.cat(fusion_blocks, dim=1)
        mm_pred = mm_cls(torch.cat(dropped_fusion, dim=1))
    else:
        dropped_embeddings = fixed_modality_dropout(
            [embeddings[m] for m in fusion_order], args.modality_dropout)
        fused_clean = torch.cat([embeddings[m] for m in fusion_order], dim=1)
        mm_pred = mm_cls(torch.cat(dropped_embeddings, dim=1))
    fusion_loss = criterion(mm_pred, labels)
    lam = domain_lambda(args, progress)

    modal_adv_loss = labels.new_tensor(0.0, dtype=torch.float)
    local_domain_loss = labels.new_tensor(0.0, dtype=torch.float)
    global_domain_loss = labels.new_tensor(0.0, dtype=torch.float)
    entropies = []
    dom_acc, modal_acc = [], []

    for modal_idx, modal_name in enumerate(modality_order):
        embedding = embeddings[modal_name]
        if args.use_modal_adv:
            modal_logits = modal_disc(
                modal_projectors[modal_name](grad_reverse(embedding, args.alpha_modal)))
            modal_labels = torch.full_like(labels, modal_idx)
            modal_adv_loss = modal_adv_loss + criterion(modal_logits, modal_labels)
            modal_acc.append((modal_logits.argmax(1) == modal_labels).float().mean().detach())

        if args.num_domains > 1:
            domain_logits = domain_disc(
                domain_projectors[modal_name](grad_reverse(embedding, args.alpha_domain)))
            local_domain_loss = local_domain_loss + criterion(domain_logits, domain_labels)
            domain_prob = F.softmax(domain_logits, dim=1).clamp_min(1e-12)
            entropies.append(-(domain_prob * domain_prob.log()).sum(dim=1).mean())
            dom_acc.append((domain_logits.argmax(1) == domain_labels).float().mean().detach())

    num_modalities = len(modality_order)
    modal_adv_loss = modal_adv_loss / num_modalities

    if args.num_domains > 1:
        local_domain_loss = local_domain_loss / num_modalities
        # Where the fusion-level adversary looks: the [E_s ; E_c] fusion (released
        # behaviour), or only one of the halves, or both halves with separate heads.
        adv_x = adv_inputs(args, fusion_order,
                           specifics if args.use_simmmdg else None,
                           shareds if args.use_simmmdg else None,
                           fused_clean)
        adv_losses, adv_accs = [], []
        for disc, x in zip(domain_disc_global, adv_x):
            logits = disc(grad_reverse(x, lam))
            adv_losses.append(criterion(logits, domain_labels))
            adv_accs.append((logits.argmax(1) == domain_labels).float().mean().detach())
        # Mean, not sum: 'both' runs two heads and must not double the pressure.
        global_domain_loss = torch.stack(adv_losses).mean()
        global_acc = torch.stack(adv_accs).mean()

        H = torch.stack(entropies)
        T = args.weight_temperature
        if args.weight_mode == 'entropy':            # released code (gradient flows through the weights)
            modality_weights = F.softmax(H / T, dim=0)
        elif args.weight_mode == 'entropy_detach':   # as the paper describes: weights treated as constants
            modality_weights = F.softmax(H.detach() / T, dim=0)
        elif args.weight_mode == 'inverted':
            modality_weights = F.softmax(-H.detach() / T, dim=0)
        elif args.weight_mode == 'shuffled':
            w = F.softmax(H.detach() / T, dim=0)
            modality_weights = w[torch.randperm(len(w), device=w.device)]
        else:                                        # uniform
            modality_weights = torch.full_like(H, 1.0 / len(H))
    else:
        modality_weights = torch.full(
            (num_modalities,), 1.0 / num_modalities, device=labels.device)

    # Multiplication by M preserves the original scale of the sum of
    # unimodal classification losses when all modality weights are uniform.
    weighted_unimodal_loss = num_modalities * sum(
        modality_weights[idx] * unimodal_losses[name]
        for idx, name in enumerate(modality_order))

    # Split the objective so that --log_grad_cos can isolate the two gradients.
    # loss_cls is the task side (fusion + weighted unimodal + any SimMMDG
    # regularisers); adv_terms holds every adversarial term under its own name, so
    # the conflict study can say WHICH adversary fights the classifier.
    loss_cls = fusion_loss + args.cls_loss * weighted_unimodal_loss
    adv_terms = {}
    if args.use_modal_adv and args.modal_adv_loss > 0:
        adv_terms['modal'] = args.modal_adv_loss * modal_adv_loss
    if args.num_domains > 1 and args.domain_adv_loss_local > 0:
        adv_terms['local'] = args.domain_adv_loss_local * local_domain_loss
    if args.num_domains > 1 and args.domain_adv_loss_global > 0:
        adv_terms['global'] = args.domain_adv_loss_global * global_domain_loss
    loss_adv = labels.new_tensor(0.0, dtype=torch.float)
    for term in adv_terms.values():
        loss_adv = loss_adv + term

    sim_stats = {}
    if args.use_simmmdg:
        sim_loss, sim_stats = simmmdg_terms(args, specifics, shareds, fusion_order,
                                            labels, sim_proj, sim_translators)
        if sim_loss is not None:
            loss_cls = loss_cls + sim_loss
    loss = loss_cls + loss_adv

    if args.check_leak:
        check_gradient_leak(
            (('video', model_video), ('flow', model_flow), ('audio', model_audio),
             ('mm_cls', mm_cls), ('modal_disc', modal_disc), ('domain_disc', domain_disc),
             ('domain_disc_global', domain_disc_global),
             ('sim_proj', sim_proj), ('sim_translators', sim_translators)),
            optim)

    optim.zero_grad()
    conflict_stats = {}
    if args.log_grad_cos:
        # Measured with autograd.grad(..., retain_graph) so the graph below is
        # untouched and the step is identical to a run without this flag.
        if isinstance(loss_adv, torch.Tensor) and loss_adv.requires_grad and adv_terms:
            conflict_stats = grad_conflict_stats(
                args, loss_cls, adv_terms, path_params or {}, encoder_params or {},
                modality_order)
    loss.backward()
    optim.step()

    stats = {'L_fusion': fusion_loss.detach()}
    if args.use_modal_adv:
        stats['L_modal_adv'] = modal_adv_loss.detach()
    for i, name in enumerate(modality_order):
        stats[f'Lcls_{name}'] = unimodal_losses[name].detach()
        # training accuracy of the head itself: with Lcls_<m> it gives the overfitting
        # trace (train accuracy rising while the held-out loss in uni_loss_<m> rises)
        stats[f'tracc_{name}'] = (unimodal_logits[name].argmax(1)
                                  == labels).float().mean().detach()
        if args.use_modal_adv:
            stats[f'modacc_{name}'] = modal_acc[i]
        if args.num_domains > 1:
            stats[f'H_{name}'] = entropies[i].detach()
            stats[f'alpha_{name}'] = modality_weights[i].detach()
            stats[f'domacc_{name}'] = dom_acc[i]
    if args.num_domains > 1:
        stats['L_dom_local'] = local_domain_loss.detach()   # already averaged over modalities
        stats['L_dom_global'] = global_domain_loss.detach()
        stats['domacc_global'] = global_acc
        # A discriminator accuracy means nothing without the prior it has to beat:
        # with an imbalanced batch, predicting the majority domain always scores high.
        counts = torch.bincount(domain_labels, minlength=args.num_domains).float()
        majority = (counts.max() / counts.sum()).detach()
        stats['dom_majority'] = majority
        stats['dom_excess_global'] = global_acc - majority
        for i, name in enumerate(modality_order):
            stats[f'dom_excess_{name}'] = dom_acc[i] - majority
        if len(adv_losses) > 1:
            for role, adv_l, adv_a in zip(ADV_ROLES[len(adv_losses)], adv_losses, adv_accs):
                stats[f'L_dom_adv_{role}'] = adv_l.detach()
                stats[f'domacc_adv_{role}'] = adv_a
    if args.log_grad_cos:
        # Always emitted, so the stats rows keep the same key set when the
        # adversarial branch is off and no adversarial gradient exists.
        for name in modality_order:
            keys = [f'cos_{name}', f'gnorm_cls_{name}', f'gnorm_adv_{name}',
                    f'enc_grad_{name}']
            for term in ('modal', 'local', 'global'):
                keys += [f'cos_{term}_{name}', f'gnorm_{term}_{name}']
            for key in keys:
                stats[key] = conflict_stats.get(
                    key, torch.zeros((), device=labels.device))
    if args.use_simmmdg:
        stats.update(sim_stats)
        stats['sim_lam'] = torch.as_tensor(float(lam), device=labels.device, dtype=torch.float)
    return mm_pred, loss, stats

def unimodal_predictions(args, embeddings, uni_heads):
    """Logits of the per-modality classifiers (v_cls / f_cls / a_cls).

    These heads are trained on one modality's embedding alone, so their accuracy is
    the "head trained on this modality only" number. Compare it with the fused head's
    accuracy when the other modality is zeroed: if the unimodal head is much better,
    fusion is suppressing that modality; if it is about equal, the modality itself is
    weak and re-balancing has little to recover.
    """
    if not uni_heads:
        return {}
    out = {}
    with torch.no_grad():
        for name, head in uni_heads.items():
            if head is not None and name in embeddings:
                out[name] = head(embeddings[name])
    return out


def validate_one_step(clip, flow, spectrogram, labels, args, model_video, model_flow, model_audio, mm_cls, model_video_ema, model_flow_ema, model_audio_ema, mm_cls_ema, criterion, uni_heads=None):
    labels = labels.cuda()
    if args.use_video:
        clip = clip['imgs'].cuda().squeeze(1)
    if args.use_flow:
        flow = flow['imgs'].cuda().squeeze(1)
    if args.use_audio:
        spectrogram = spectrogram.unsqueeze(1).cuda()

    with torch.no_grad():
        if args.use_video:
            x_slow, x_fast = model_video.module.backbone.get_feature(clip)
            v_feat = (x_slow, x_fast)
            v_feat = model_video.module.backbone.get_predict(v_feat)
            v_emd = model_video.module.backbone.avg_pool(v_feat)
            v_emd = v_norm(v_emd)
        if args.use_flow:
            f_feat = model_flow.module.backbone.get_feature(flow)
            f_feat = model_flow.module.backbone.get_predict(f_feat)
            f_emd = model_flow.module.backbone.avg_pool(f_feat)
            f_emd = f_norm(f_emd)
        if args.use_audio:
            a_feat = model_audio.audnet.get_feature(spectrogram)
            a_feat = model_audio.audnet.get_predict(a_feat)
            a_emd = model_audio.audnet.avg_pool(a_feat)
            a_emd = a_norm(a_emd)

        embeddings = {}
        if args.use_video:
            embeddings['v'] = v_emd
        if args.use_flow:
            embeddings['f'] = f_emd
        if args.use_audio:
            embeddings['a'] = a_emd
        # Same layout as training, including the SimMMDG [E_s ; E_c] reordering.
        feat = build_eval_feature(args, embeddings)

        predict = mm_cls(feat)
        loss = criterion(predict, labels)
        uni = unimodal_predictions(args, embeddings, uni_heads)
        uni_loss = {name: criterion(logits, labels) for name, logits in uni.items()}

    if not args.use_ema:
        # --no_ema: there is no second set of weights, so the EMA prediction is the
        # student prediction. Returning it keeps the caller (and the log columns) unchanged.
        return predict, loss, predict, loss, uni, uni_loss

    with torch.no_grad():
        if args.use_video:
            x_slow, x_fast = model_video_ema.module.backbone.get_feature(clip)
            v_feat = (x_slow, x_fast)
            v_feat = model_video_ema.module.backbone.get_predict(v_feat)
            v_emd = model_video_ema.module.backbone.avg_pool(v_feat)
            v_emd = v_norm(v_emd)
        if args.use_flow:
            f_feat = model_flow_ema.module.backbone.get_feature(flow)
            f_feat = model_flow_ema.module.backbone.get_predict(f_feat)
            f_emd = model_flow_ema.module.backbone.avg_pool(f_feat)
            f_emd = f_norm(f_emd)
        if args.use_audio:
            a_feat = model_audio_ema.audnet.get_feature(spectrogram)
            a_feat = model_audio_ema.audnet.get_predict(a_feat)
            a_emd = model_audio_ema.audnet.avg_pool(a_feat)
            a_emd = a_norm(a_emd)

        embeddings = {}
        if args.use_video:
            embeddings['v'] = v_emd
        if args.use_flow:
            embeddings['f'] = f_emd
        if args.use_audio:
            embeddings['a'] = a_emd
        # Same layout as training, including the SimMMDG [E_s ; E_c] reordering.
        feat = build_eval_feature(args, embeddings)

        predict_ema = mm_cls_ema(feat)
        loss_ema = criterion(predict_ema, labels)
        # evaluate the unimodal heads on the same features the fused EMA head sees,
        # so acc_uni_<m> is comparable with acc_ema
        uni = unimodal_predictions(args, embeddings, uni_heads)
        uni_loss = {name: criterion(logits, labels) for name, logits in uni.items()}

    return predict, loss, predict_ema, loss_ema, uni, uni_loss

def test_one_step(clip, flow, spectrogram, labels, args, model_video_ema, model_flow_ema, model_audio_ema, mm_cls_ema, criterion, uni_heads=None):
    labels = labels.cuda()
    if args.use_video:
        clip = clip['imgs'].cuda().squeeze(1)
    if args.use_flow:
        flow = flow['imgs'].cuda().squeeze(1)
    if args.use_audio:
        spectrogram = spectrogram.unsqueeze(1).cuda()

    with torch.no_grad():
        if args.use_video:
            x_slow, x_fast = model_video_ema.module.backbone.get_feature(clip)
            v_feat = (x_slow, x_fast)
            v_feat = model_video_ema.module.backbone.get_predict(v_feat)
            v_emd = model_video_ema.module.backbone.avg_pool(v_feat)
            v_emd = v_norm(v_emd)
        if args.use_flow:
            f_feat = model_flow_ema.module.backbone.get_feature(flow)
            f_feat = model_flow_ema.module.backbone.get_predict(f_feat)
            f_emd = model_flow_ema.module.backbone.avg_pool(f_feat)
            f_emd = f_norm(f_emd)
        if args.use_audio:
            a_feat = model_audio_ema.audnet.get_feature(spectrogram)
            a_feat = model_audio_ema.audnet.get_predict(a_feat)
            a_emd = model_audio_ema.audnet.avg_pool(a_feat)
            a_emd = a_norm(a_emd)

        embeddings = {}
        if args.use_video:
            embeddings['v'] = v_emd
        if args.use_flow:
            embeddings['f'] = f_emd
        if args.use_audio:
            embeddings['a'] = a_emd
        # Same layout as training, including the SimMMDG [E_s ; E_c] reordering.
        feat = build_eval_feature(args, embeddings)

        predict_ema = mm_cls_ema(feat)
        loss_ema = criterion(predict_ema, labels)
        uni = unimodal_predictions(args, embeddings, uni_heads)
        uni_loss = {name: criterion(logits, labels) for name, logits in uni.items()}

    return predict_ema, loss_ema, uni, uni_loss

class PredHead(nn.Module):
    def __init__(self, input_dim=2816, out_dim=8, hidden=512):
        super(PredHead, self).__init__()
        self.enc_net = nn.Sequential(
          nn.Linear(input_dim, hidden),
          nn.ReLU(),
          nn.Dropout(p=0.5),
          nn.Linear(hidden, out_dim)
        )

    def forward(self, feat):
        return self.enc_net(feat)

class LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.layernorm = nn.LayerNorm(normalized_shape)

    def forward(self, feat):
        feat = self.layernorm(feat)
        return feat

class ProjectHead(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(p=0.5),
        )

    def forward(self, feat):
        return self.projector(feat)

class Classifier(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.classifier = nn.Linear(input_dim, output_dim)

    def forward(self, feat):
        return self.classifier(feat)

class DomainClassifier(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, output_dim),
        )

    def forward(self, feat):
        return self.classifier(feat)

class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, feat, alpha):
        ctx.alpha = alpha
        return feat.view_as(feat)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None

def grad_reverse(feat, alpha):
    return GradientReversalLayer.apply(feat, alpha)


# --------------------------------------------------------------------------
# SimMMDG (Dong et al., "SimMMDG: A Simple and Effective Framework for
# Multi-modal Domain Generalization"), integrated on top of the adversaries.
# --------------------------------------------------------------------------

def dann_lambda(progress):
    """DANN schedule, Eq. of Ganin et al.: 0 at the start, 1 at the end."""
    p = min(max(float(progress), 0.0), 1.0)
    return 2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0


def domain_lambda(args, progress):
    """GRL coefficient for the fusion domain discriminator."""
    if not args.dann_ramp:
        return args.alpha_domain
    return args.adv_weight * dann_lambda(0.0 if progress is None else progress)


def split_specific_shared(feat):
    """Split an embedding in place, as the paper does: first half = shared,
    second half = specific. Returns (E_s, E_c)."""
    half = feat.size(1) // 2
    return feat[:, half:], feat[:, :half]


def fuse_split(specifics, shareds, order):
    """[E_s ; E_c] per modality, concatenated -- the SimMMDG fusion vector."""
    return torch.cat([torch.cat([specifics[m], shareds[m]], dim=1) for m in order], dim=1)


def fusion_order_for(args):
    """Modality order shared by train / validate / test."""
    order = [m for m, on in (('v', args.use_video), ('a', args.use_audio),
                             ('f', args.use_flow)) if on]
    if order == ['a', 'f']:
        order = ['f', 'a']
    return order


def build_eval_feature(args, embeddings):
    """Fusion vector for evaluation; mirrors the training path exactly so that the
    classifier sees the same layout it was trained on."""
    order = fusion_order_for(args)
    if args.use_simmmdg:
        specifics, shareds = {}, {}
        for m in order:
            specifics[m], shareds[m] = split_specific_shared(embeddings[m])
        return fuse_split(specifics, shareds, order)
    return torch.cat([embeddings[m] for m in order], dim=1)


ADV_ROLES = {2: ('specific', 'shared')}   # role order of the 'both' input list


def adv_inputs(args, order, specifics, shareds, fused_clean):
    """The tensor(s) the fusion-level domain adversary reads, per --adv_target."""
    if args.adv_target == 'fused' or specifics is None:
        return [fused_clean]
    shared_cat = torch.cat([shareds[m] for m in order], dim=1)
    specific_cat = torch.cat([specifics[m] for m in order], dim=1)
    if args.adv_target == 'shared':
        return [shared_cat]
    if args.adv_target == 'specific':
        return [specific_cat]
    return [specific_cat, shared_cat]     # 'both': two heads, mean of their losses


def adv_head_dims(args, input_dim):
    """Input width of each fusion-level discriminator under --adv_target."""
    chunk = input_dim // 2
    return {'fused': [input_dim], 'shared': [chunk], 'specific': [chunk],
            'both': [chunk, chunk]}[args.adv_target]


# --------------------------------------------------------------------------
# --contrib_analysis: modality contribution to the fusion loss, on the
# checkpoint, over the held-out source validation split.
#
#   delta_m = CE(modality m zeroed) - CE(both modalities)
#
# Positive means removing m raises the loss, i.e. m helps. Zeroing a modality's
# embedding block is exactly what fixed_modality_dropout does during training, so
# every condition stays in-distribution (the network has seen zeroed blocks).
# --------------------------------------------------------------------------

def modality_embeddings(args, clip, flow, spectrogram,
                        model_video, model_flow, model_audio):
    """Per-modality embeddings, exactly as validate_one_step / test_one_step build them."""
    emb = {}
    with torch.no_grad():
        if args.use_video:
            x_slow, x_fast = model_video.module.backbone.get_feature(clip)
            v_feat = model_video.module.backbone.get_predict((x_slow, x_fast))
            emb['v'] = v_norm(model_video.module.backbone.avg_pool(v_feat))
        if args.use_flow:
            f_feat = model_flow.module.backbone.get_feature(flow)
            f_feat = model_flow.module.backbone.get_predict(f_feat)
            emb['f'] = f_norm(model_flow.module.backbone.avg_pool(f_feat))
        if args.use_audio:
            a_feat = model_audio.audnet.get_feature(spectrogram)
            a_feat = model_audio.audnet.get_predict(a_feat)
            emb['a'] = a_norm(model_audio.audnet.avg_pool(a_feat))
    return emb


def fusion_ce_variants(args, emb, labels, mm_cls):
    """Per-sample CE, prediction and confidence signals for every condition."""
    order = fusion_order_for(args)
    out = {}
    for removed in [None] + order:
        feats = {k: (torch.zeros_like(v) if k == removed else v) for k, v in emb.items()}
        logits = mm_cls(build_eval_feature(args, feats))
        key = None if removed is None else removed
        out[key] = (
            F.cross_entropy(logits, labels, reduction='none').detach().cpu(),
            logits.argmax(1).detach().cpu(),
            {name: value.detach().cpu()
             for name, value in prediction_signals(logits).items()})
    return out


SIGNALS = ('maxp', 'entropy', 'margin', 'energy')
# Every signal is oriented so that a HIGHER value means MORE confident, which is what
# makes the AUC numbers comparable across them: entropy and energy flip sign.
SIGNAL_ORIENTATION = {'maxp': 1.0, 'entropy': -1.0, 'margin': 1.0, 'energy': -1.0}


def prediction_signals(logits):
    """Confidence signals of one prediction: max prob, entropy, margin, energy.

    The three probability-based ones are sensitive to the tail in different degrees;
    energy uses the logit scale, so it is not a monotone function of them and can rank
    samples differently.
    """
    logp = F.log_softmax(logits, dim=1)
    prob = logp.exp()
    top2 = prob.topk(2, dim=1).values
    return {
        'maxp': top2[:, 0],
        'entropy': -(prob * logp).sum(dim=1),
        'margin': top2[:, 0] - top2[:, 1],
        'energy': -torch.logsumexp(logits, dim=1),
    }


def expected_calibration_error(confidence, correct, bins=15):
    """Binned ECE: sum_b (n_b/n) * |accuracy_b - mean confidence_b|.

    Calibration catches what the CE comparison misses: a branch can leave the target
    loss flat while making the fused prediction systematically over-confident, and
    that is usually what source overfitting looks like first.
    """
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if confidence.size == 0:
        return float('nan')
    index = np.clip(np.minimum((confidence * bins).astype(int), bins - 1), 0, bins - 1)
    total = confidence.size
    ece = 0.0
    for b in range(bins):
        mask = index == b
        if not mask.any():
            continue
        ece += (mask.sum() / total) * abs(correct[mask].mean()
                                          - confidence[mask].mean())
    return float(ece)


def set_branch_trainable(params, trainable):
    for p in params:
        p.requires_grad = trainable


def _auc(score, positive):
    """Rank AUC of `score` for ranking the `positive` samples highest, ties averaged.

    Returns nan when one class is absent. No scipy: average ranks are computed
    directly, so heavy ties (common for energy, and for identical logits) are handled
    instead of broken by an unstable sort.
    """
    positive = np.asarray(positive, dtype=bool)
    score = np.asarray(score, dtype=np.float64)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(score, kind='mergesort')
    ordered = score[order]
    ranks = np.empty(len(score), dtype=np.float64)
    start = 0
    while start < len(ordered):
        stop = start
        while stop + 1 < len(ordered) and ordered[stop + 1] == ordered[start]:
            stop += 1
        ranks[order[start:stop + 1]] = 0.5 * (start + stop) + 1.0
        start = stop + 1
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def condition_name(key):
    return 'both' if key is None else f'no_{key}'


def disagreement_columns(data):
    """Pairs of conditions whose argmax differs, e.g. the two single-modality views."""
    keys = [None] + list(data['order'])
    out = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            out[f'disagree_{condition_name(keys[i])}_{condition_name(keys[j])}'] = (
                data['pred'][keys[i]] != data['pred'][keys[j]])
    return out


def signal_quality(data):
    """AUC of each signal for ranking this model's own errors, per condition."""
    rows = []
    for key in [None] + list(data['order']):
        error = ~data['correct'][key]
        row = {'split': data['split'], 'kind': 'error',
               'target': condition_name(key), 'n': int(len(error)),
               'n_error': int(error.sum())}
        for signal in SIGNALS:
            row[signal] = _auc(SIGNAL_ORIENTATION[signal] * data['signals'][key][signal],
                               error)
        rows.append(row)
    return rows


def view_selection_signal(data):
    """Can a signal pick the correct view where the two views disagree?

    On samples where exactly one single-modality view is right, the score is
    conf(a-only) - conf(b-only) and the positive class is 'the a-only view is
    correct'. AUC 0.5 means the confidence difference says nothing about which view
    to trust -- the quantity needed to weight modalities at test time.
    """
    order = data['order']
    rows = []
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            a, b = order[i], order[j]
            # condition key m == 'modality m zeroed', so the a-only view is key b
            a_only_right = data['correct'][b]
            b_only_right = data['correct'][a]
            mask = a_only_right != b_only_right
            row = {'split': data['split'], 'kind': 'select', 'target': f'{a}/{b}',
                   'n': int(mask.sum()), 'n_error': int(a_only_right[mask].sum())}
            for signal in SIGNALS:
                score = SIGNAL_ORIENTATION[signal] * (data['signals'][b][signal]
                                                      - data['signals'][a][signal])
                row[signal] = _auc(score[mask], a_only_right[mask])
            rows.append(row)
    return rows


def _boot_ci(values, rng, iters):
    """Percentile bootstrap CI of the mean of `values` (numpy array)."""
    n = len(values)
    if n < 2 or iters <= 0:
        return float('nan'), float('nan')
    idx = rng.integers(0, n, size=(iters, n))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def collect_contrib_samples(args, dataloader, models, mm_cls, split_name, domain_names,
                            uni_heads=None):
    """Per-sample CE / correctness for 'both' and for each modality zeroed.

    models = (model_video, model_flow, model_audio); pass the EMA ones, i.e. the
    weights the final test uses. Loaders run with shuffle=False, so row i is the
    same sample across runs with the same datapath: the dumps are pairable.
    """
    model_video, model_flow, model_audio = models
    order = fusion_order_for(args)
    ce, correct, pred, signals = {None: []}, {None: []}, {None: []}, {None: {}}
    uni_correct = {}
    for m in order:
        ce[m], correct[m], pred[m] = [], [], []
        signals[m] = {name: [] for name in SIGNALS}
        if uni_heads and m in uni_heads:
            uni_correct[m] = []
    signals[None] = {name: [] for name in SIGNALS}
    labels_all, dom_all = [], []
    for (clip, flow, spectrogram, labels, domain_labels) in dataloader:
        if args.use_video:
            clip = clip['imgs'].cuda().squeeze(1)
        if args.use_flow:
            flow = flow['imgs'].cuda().squeeze(1)
        if args.use_audio:
            spectrogram = spectrogram.unsqueeze(1).cuda()
        with torch.no_grad():
            emb = modality_embeddings(args, clip, flow, spectrogram,
                                      model_video, model_flow, model_audio)
            variants = fusion_ce_variants(args, emb, labels.cuda(), mm_cls)
            # the "trained on this modality alone" heads, for the weak-vs-suppressed
            # comparison against the fused head with the other modality zeroed
            uni = unimodal_predictions(args, emb, uni_heads)
        for key, (ce_k, pred_k, sig_k) in variants.items():
            ce[key].append(ce_k)
            pred[key].append(pred_k)
            correct[key].append((pred_k == labels))
            for name in SIGNALS:
                signals[key][name].append(sig_k[name])
        for name, logits in uni.items():
            uni_correct[name].append(logits.argmax(1).detach().cpu() == labels)
        labels_all.append(labels.clone())
        dom_all.append(domain_labels.clone())
    return {
        'split': split_name,
        'order': order,
        'domain_names': domain_names,
        'ce': {k: torch.cat(v).numpy().astype(np.float64) for k, v in ce.items()},
        'pred': {k: torch.cat(v).numpy().astype(int) for k, v in pred.items()},
        'signals': {k: {name: torch.cat(v).numpy().astype(np.float64)
                        for name, v in d.items()} for k, d in signals.items()},
        'correct': {k: torch.cat(v).numpy().astype(bool) for k, v in correct.items()},
        'uni_correct': {k: torch.cat(v).numpy().astype(bool)
                        for k, v in uni_correct.items()},
        'labels': torch.cat(labels_all).numpy().astype(int),
        'domains': torch.cat(dom_all).numpy().astype(int),
    }


def summarize_contrib(args, data, bootstrap, min_group):
    """Group the per-sample deltas by overall / domain / class / (domain, class).

    With a single domain (a target split) the domain and domain_class rows would
    duplicate the class rows, so they are skipped.
    """
    order, ce, hit = data['order'], data['ce'], data['correct']
    dom, cls = data['domains'], data['labels']
    dom_names = data['domain_names']
    multi_domain = len(set(dom.tolist())) > 1

    scopes = [('overall', 'all', np.ones(len(cls), dtype=bool))]
    if multi_domain:
        for d in sorted(set(dom.tolist())):
            scopes.append(('domain', dom_names.get(d, str(d)), dom == d))
    for c in sorted(set(cls.tolist())):
        scopes.append(('class', f'class{c}', cls == c))
    if multi_domain:
        for d in sorted(set(dom.tolist())):
            for c in sorted(set(cls.tolist())):
                mask = (dom == d) & (cls == c)
                if mask.sum() >= min_group:
                    scopes.append(('domain_class', f'{dom_names.get(d, d)}/class{c}',
                                   mask))

    rng = np.random.default_rng(1000 + int(args.seed))
    rows = []
    for scope, group, mask in scopes:
        n = int(mask.sum())
        if n < 2 or (n < min_group and scope != 'overall'):
            continue
        row = {'split': data['split'], 'scope': scope, 'group': group, 'n': n,
               'ce_both': float(ce[None][mask].mean()),
               'acc_both': float(hit[None][mask].mean()),
               'ece_both': expected_calibration_error(
                   data['signals'][None]['maxp'][mask], hit[None][mask])}
        # A calibration claim ("D3 ECE improves") needs an interval: ECE is a
        # biased, noisy functional of the sample, so a bare point estimate across two
        # runs cannot separate the effect from seed noise. Bootstrapped on the overall
        # row only -- per-class cells are too small for a stable interval.
        row['ece_both_lo'] = row['ece_both']
        row['ece_both_hi'] = row['ece_both']
        if scope == 'overall' and bootstrap > 0:
            conf_both = data['signals'][None]['maxp'][mask]
            hit_both = hit[None][mask]
            samples = np.empty(bootstrap)
            for b in range(bootstrap):
                idx = rng.integers(0, n, size=n)
                samples[b] = expected_calibration_error(conf_both[idx], hit_both[idx])
            row['ece_both_lo'] = float(np.percentile(samples, 2.5))
            row['ece_both_hi'] = float(np.percentile(samples, 97.5))
        for m in order:
            delta = ce[m][mask] - ce[None][mask]       # per-sample, paired
            lo, hi = _boot_ci(delta, rng, bootstrap)
            row[f'ce_no_{m}'] = float(ce[m][mask].mean())
            row[f'delta_{m}'] = float(delta.mean())
            row[f'delta_{m}_lo'] = lo
            row[f'delta_{m}_hi'] = hi
            row[f'acc_no_{m}'] = float(hit[m][mask].mean())
            row[f'ece_no_{m}'] = expected_calibration_error(
                data['signals'][m]['maxp'][mask], hit[m][mask])
            all_hit = data.get('uni_correct', {}).get(m)
            if all_hit is not None:
                row[f'acc_uni_{m}'] = float(all_hit[mask].mean())
        rows.append(row)
    return rows


def complementarity(data):
    """Pairwise 'unique sufficiency' counts between the single-modality conditions.

    correct[b] is the prediction with modality b zeroed (i.e. 'a alone' for the
    pair (a, b)), so only_a = correct[b] & ~correct[a] counts the samples that the
    a-only view gets right and the b-only view gets wrong: a's unique headroom.
    """
    order, hit = data['order'], data['correct']
    out = []
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            a, b = order[i], order[j]
            both = hit[a] & hit[b]
            neither = ~hit[a] & ~hit[b]
            out.append({
                'a': a, 'b': b, 'n': int(len(hit[a])),
                'both_right': int(both.sum()),
                'only_a': int((hit[b] & ~hit[a]).sum()),
                'only_b': int((hit[a] & ~hit[b]).sum()),
                'neither': int(neither.sum()),
                'union_right': int((hit[a] | hit[b]).sum()),
            })
    return out


def _ks_stat(a, b):
    """Two-sample Kolmogorov-Smirnov statistic (no scipy needed)."""
    a, b = np.sort(a), np.sort(b)
    grid = np.unique(np.concatenate([a, b]))
    ca = np.searchsorted(a, grid, side='right') / len(a)
    cb = np.searchsorted(b, grid, side='right') / len(b)
    return float(np.max(np.abs(ca - cb)))


def _wasserstein1(a, b, n=2000):
    """1-D Wasserstein-1 (earth mover) distance between two samples."""
    q = (np.arange(n) + 0.5) / n
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def compare_splits(args, datasets, bootstrap, min_group):
    """Does the modality-usefulness distribution differ between two splits?

    Compares the per-sample delta_m = CE(m zeroed) - CE(both) of the reference
    split (source validation) against each other split (a target), class-matched so
    that a difference in class prevalence cannot masquerade as a change in modality
    usefulness. Per modality and group it reports:
      diff        mean(delta on the other split) - mean(delta on the reference),
                  with an independent two-sample bootstrap CI
      share_neg   fraction of samples for which removing m HELPS (delta < 0)
      ks / w1     how far apart the two per-sample distributions are, not just
                  their means
    """
    ref = datasets[0]
    rng = np.random.default_rng(2000 + int(args.seed))
    rows = []
    for data in datasets[1:]:
        scopes = [('overall', 'all',
                   np.ones(len(ref['labels']), dtype=bool),
                   np.ones(len(data['labels']), dtype=bool))]
        shared_classes = sorted(set(ref['labels'].tolist()) & set(data['labels'].tolist()))
        for c in shared_classes:
            scopes.append(('class', f'class{c}', ref['labels'] == c, data['labels'] == c))
        for scope, group, mask_ref, mask_cmp in scopes:
            n_ref, n_cmp = int(mask_ref.sum()), int(mask_cmp.sum())
            if n_ref < min_group or n_cmp < min_group:
                continue
            for m in ref['order']:
                d_ref = ref['ce'][m][mask_ref] - ref['ce'][None][mask_ref]
                d_cmp = data['ce'][m][mask_cmp] - data['ce'][None][mask_cmp]
                diff = float(d_cmp.mean() - d_ref.mean())
                lo = hi = float('nan')
                if bootstrap > 0:
                    br = d_ref[rng.integers(0, n_ref, size=(bootstrap, n_ref))].mean(1)
                    bc = d_cmp[rng.integers(0, n_cmp, size=(bootstrap, n_cmp))].mean(1)
                    delta_boot = bc - br
                    lo = float(np.percentile(delta_boot, 2.5))
                    hi = float(np.percentile(delta_boot, 97.5))
                rows.append({
                    'ref_split': ref['split'], 'cmp_split': data['split'],
                    'scope': scope, 'group': group, 'modality': m,
                    'n_ref': n_ref, 'n_cmp': n_cmp,
                    'mean_ref': float(d_ref.mean()), 'mean_cmp': float(d_cmp.mean()),
                    'diff': diff, 'diff_lo': lo, 'diff_hi': hi,
                    'median_ref': float(np.median(d_ref)),
                    'median_cmp': float(np.median(d_cmp)),
                    'share_neg_ref': float((d_ref < 0).mean()),
                    'share_neg_cmp': float((d_cmp < 0).mean()),
                    'share_neg_diff': float((d_cmp < 0).mean() - (d_ref < 0).mean()),
                    'ks': _ks_stat(d_ref, d_cmp),
                    'w1': _wasserstein1(d_ref, d_cmp),
                    'acc_both_ref': float(ref['correct'][None][mask_ref].mean()),
                    'acc_both_cmp': float(data['correct'][None][mask_cmp].mean()),
                })
                if data.get('uni_correct'):
                    for m in ref['order']:
                        hit = data['uni_correct'].get(m)
                        if hit is not None:
                            rows[-1][f'acc_uni_{m}_cmp'] = float(hit[mask_cmp].mean())
    return rows


def dump_contrib_samples(path, datasets):
    """One row per sample and condition, so paired tests need no retraining.

    Per condition (`both`, then one per zeroed modality) the file carries the CE, the
    prediction, its correctness and the four confidence signals; the disagreement
    columns say whether two conditions predict different classes.
    """
    order = datasets[0]['order']
    keys = [None] + list(order)
    cols = ['split', 'row', 'label', 'domain', 'ce_both', 'pred_both', 'correct_both']
    cols += [f'{signal}_both' for signal in SIGNALS]
    for m in order:
        cols += [f'ce_no_{m}', f'pred_no_{m}', f'correct_no_{m}']
        cols += [f'{signal}_no_{m}' for signal in SIGNALS]
    cols += [f'delta_{m}' for m in order]
    cols += sorted(disagreement_columns(datasets[0]))
    with open(path, 'w') as handle:
        handle.write(','.join(cols) + '\n')
        for data in datasets:
            disagree = disagreement_columns(data)
            n = len(data['labels'])
            for i in range(n):
                row = [data['split'], str(i), str(data['labels'][i]),
                       str(data['domains'][i]),
                       f"{data['ce'][None][i]:.6f}", str(data['pred'][None][i]),
                       str(int(data['correct'][None][i]))]
                row += [f"{data['signals'][None][s][i]:.6f}" for s in SIGNALS]
                for m in order:
                    row += [f"{data['ce'][m][i]:.6f}", str(data['pred'][m][i]),
                            str(int(data['correct'][m][i]))]
                    row += [f"{data['signals'][m][s][i]:.6f}" for s in SIGNALS]
                row += [f"{data['ce'][m][i] - data['ce'][None][i]:.6f}" for m in order]
                row += [str(int(disagree[c][i])) for c in sorted(disagree)]
                handle.write(','.join(row) + '\n')


def contribution_pass(args, splits, models, mm_cls, bootstrap=2000, min_group=10,
                      out_path=None, samples_path=None, compare_path=None,
                      signals_path=None, uni_heads=None):
    """Run the three conditions on every split, then summarise, dump and report.

    splits: list of (split_name, dataloader, domain_names) triples; the first is
    the reference (source validation) for the cross-split comparison.
    """
    print('[contrib] delta_m = CE(m zeroed) - CE(both), positive = m helps',
          flush=True)
    datasets, rows = [], []
    for split_name, loader, domain_names in splits:
        data = collect_contrib_samples(args, loader, models, mm_cls,
                                       split_name, domain_names,
                                       uni_heads=uni_heads)
        datasets.append(data)
        rows.extend(summarize_contrib(args, data, bootstrap, min_group))

    order = datasets[0]['order']
    fmt = lambda v: '   nan' if v != v else f'{v:+.4f}'
    for data in datasets:
        print(f'[contrib] {data["split"]} (n={len(data["labels"])})', flush=True)
        head = f'  {"scope":13s} {"group":22s} {"n":>4s} {"CE_both":>7s} {"acc":>6s}'
        for m in order:
            head += f' | delta_{m} [95% CI]'.rjust(26)
        print(head, flush=True)
        for row in rows:
            if row['split'] != data['split']:
                continue
            line = (f'  {row["scope"]:13s} {row["group"]:22s} {row["n"]:4d} '
                    f'{row["ce_both"]:7.4f} {row["acc_both"]:6.3f}')
            for m in order:
                line += (f' | {fmt(row[f"delta_{m}"])} '
                         f'[{fmt(row[f"delta_{m}_lo"])},{fmt(row[f"delta_{m}_hi"])}]'
                         ).rjust(26)
            print(line, flush=True)

    print('[contrib] complementarity: samples each single-modality view gets right '
          'and the other gets wrong', flush=True)
    for data in datasets:
        for c in complementarity(data):
            n = max(c['n'], 1)
            print(f'  {data["split"]:18s} {c["a"]}/{c["b"]}  n={c["n"]:5d}  '
                  f'both right {c["both_right"]:5d} ({100 * c["both_right"] / n:5.1f}%)  '
                  f'only {c["a"]} {c["only_a"]:4d} ({100 * c["only_a"] / n:5.1f}%)  '
                  f'only {c["b"]} {c["only_b"]:4d} ({100 * c["only_b"] / n:5.1f}%)  '
                  f'both wrong {c["neither"]:5d} ({100 * c["neither"] / n:5.1f}%)  '
                  f'union {c["union_right"]:5d} ({100 * c["union_right"] / n:5.1f}%)',
                  flush=True)

    # ---- calibration: the piece the CE delta does not show -------------------
    print('[contrib] calibration (ECE, 15 bins; lower is better) and audio CE '
          'contribution', flush=True)
    head = f'  {"split":18s} {"acc_fused":>9s} {"ece_fused [95% CI]":>26s}'
    for m in order:
        head += f' {("ece no_" + m):>10s} {("delta_" + m):>10s}'
    print(head, flush=True)
    for row in rows:
        if row['scope'] != 'overall':
            continue
        line = (f'  {row["split"]:18s} {row["acc_both"]:9.4f} '
                f'{row["ece_both"]:9.4f} '
                f'[{row["ece_both_lo"]:+.4f},{row["ece_both_hi"]:+.4f}]'.rjust(17))
        for m in order:
            line += f' {row[f"ece_no_{m}"]:10.4f} {row[f"delta_{m}"]:+10.4f}'
        print(line, flush=True)
    print('  delta_m = CE(m zeroed) - CE(both), so delta_a > 0 means removing audio '
          'no longer helps: audio has stopped contributing', flush=True)

    # ---- is the modality weak, or is fusion suppressing it? -----------------
    # acc_no_<m> is the FUSED head with the other modality zeroed; acc_uni_<m> is a
    # head trained on modality m alone. If the unimodal head is clearly better, the
    # fusion is suppressing that modality and balancing has something to recover; if
    # the two are about equal, the modality itself is weak.
    if any('uni_correct' in d and d['uni_correct'] for d in datasets):
        print('[contrib] weak modality or suppressed modality? fused head with one '
              'modality zeroed vs a head trained on that modality alone', flush=True)
        header = f'  {"split":18s} {"acc_fused":>9s}'
        for m in order:
            header += f' {("fused no_" + m):>11s} {("head " + m):>8s} {("gap"):>8s}'
        print(header, flush=True)
        for data in datasets:
            uni = data.get('uni_correct') or {}
            if not uni:
                continue
            line = (f'  {data["split"]:18s} '
                    f'{data["correct"][None].mean():9.4f}')
            for m in order:
                fused_m = data['correct'][m].mean()      # condition m zeroed
                if m in uni:
                    line += (f' {fused_m:11.4f} {uni[m].mean():8.4f} '
                             f'{uni[m].mean() - fused_m:+8.4f}')
                else:
                    line += f' {fused_m:11.4f} {"-":>8s} {"-":>8s}'
            print(line, flush=True)
        print('  a positive gap means the head trained on that modality alone beats the '
              'fused head with the other modality removed -> fusion suppresses it',
              flush=True)

    # ---- does the usefulness distribution actually move with the domain? ----
    compare = []
    if len(datasets) > 1:
        compare = compare_splits(args, datasets, bootstrap, min_group)
        print('[contrib] cross-split comparison of the per-sample delta_m '
              '(class-matched): diff = mean(other) - mean(reference), '
              'share<0 = fraction where removing m helps', flush=True)
        head = (f'  {"ref -> cmp":34s} {"scope":8s} {"group":9s} {"m":2s} '
                f'{"n":>9s} {"mean_ref":>9s} {"mean_cmp":>9s} {"diff [95% CI]":>26s} '
                f'{"share<0":>13s} {"KS":>6s} {"W1":>6s}')
        print(head, flush=True)
        last_key = None
        for row in compare:
            key = (row['ref_split'], row['cmp_split'])
            if key != last_key:
                print(f'  {row["ref_split"] + " -> " + row["cmp_split"]:34s}',
                      flush=True)
                last_key = key
            ci = (f'{fmt(row["diff"])} [{fmt(row["diff_lo"])},{fmt(row["diff_hi"])}]'
                  if row['diff_lo'] == row['diff_lo'] else f'{fmt(row["diff"])} [nan,nan]')
            verdict = ''
            if row['diff_lo'] == row['diff_lo']:
                verdict = ' *' if (row['diff_lo'] > 0 or row['diff_hi'] < 0) else ''
            print(f'  {"":34s} {row["scope"]:8s} {row["group"]:9s} '
                  f'{row["modality"]:2s} {row["n_ref"]:4d}/{row["n_cmp"]:<4d} '
                  f'{row["mean_ref"]:+9.4f} {row["mean_cmp"]:+9.4f} {ci:>26s} '
                  f'{100 * row["share_neg_ref"]:5.1f}%/{100 * row["share_neg_cmp"]:5.1f}%'
                  f' {row["ks"]:6.3f} {row["w1"]:6.3f}{verdict}', flush=True)
        n_sig = sum(1 for r in compare
                    if r['diff_lo'] == r['diff_lo']
                    and (r['diff_lo'] > 0 or r['diff_hi'] < 0))
        print(f'  (* = the 95% CI of the difference excludes 0; {n_sig} of '
              f'{len(compare)} cells)', flush=True)

    # ---- which signal is worth using to weight the views? ----------------
    sig_rows = []
    for data in datasets:
        sig_rows.extend(signal_quality(data))
        sig_rows.extend(view_selection_signal(data))
    if sig_rows:
        print('[contrib] signals: AUC, oriented so that >0.5 means informative '
              '(0.5 = useless, nan = one class absent)', flush=True)
        print(f'  {"split":18s} {"kind":7s} {"target":7s} {"n":>5s} {"n_err":>6s} '
              + ' '.join(f'{s:>8s}' for s in SIGNALS), flush=True)
        for row in sig_rows:
            print(f'  {row["split"]:18s} {row["kind"]:7s} {row["target"]:7s} '
                  f'{row["n"]:5d} {row["n_error"]:6d} '
                  + ' '.join(f'{row[s]:8.3f}' if row[s] == row[s] else '     nan'
                             for s in SIGNALS), flush=True)
        print('  kind=error: does the signal rank this model\'s own errors '
              '(per condition; "both" is the fused confidence)', flush=True)
        print('  kind=select: on samples where the two views disagree, does '
              'conf(a-only)-conf(b-only) pick the correct view', flush=True)

    if samples_path:
        dump_contrib_samples(samples_path, datasets)
        print(f'[contrib] wrote {samples_path}', flush=True)
    if compare_path and compare:
        cols = ['ref_split', 'cmp_split', 'scope', 'group', 'modality', 'n_ref', 'n_cmp',
                'mean_ref', 'mean_cmp', 'diff', 'diff_lo', 'diff_hi', 'median_ref',
                'median_cmp', 'share_neg_ref', 'share_neg_cmp', 'share_neg_diff',
                'ks', 'w1', 'acc_both_ref', 'acc_both_cmp']
        with open(compare_path, 'w') as handle:
            handle.write(','.join(cols) + '\n')
            for row in compare:
                handle.write(','.join(
                    str(row[c]) if c in ('ref_split', 'cmp_split', 'scope', 'group',
                                         'modality', 'n_ref', 'n_cmp')
                    else f'{row[c]:.6f}' for c in cols) + '\n')
        print(f'[contrib] wrote {compare_path}', flush=True)
    if out_path:
        cols = (['split', 'scope', 'group', 'n', 'ce_both', 'acc_both', 'ece_both',
                 'ece_both_lo', 'ece_both_hi']
                + [c for m in order for c in
                   (f'ce_no_{m}', f'delta_{m}', f'delta_{m}_lo', f'delta_{m}_hi',
                    f'acc_no_{m}', f'ece_no_{m}', f'acc_uni_{m}')])
        with open(out_path, 'w') as handle:
            handle.write(','.join(cols) + '\n')
            for row in rows:
                handle.write(','.join(
                    str(row[c]) if c in ('split', 'scope', 'group', 'n')
                    else (f'{row[c]:.6f}' if c in row else '')
                    for c in cols) + '\n')
        print(f'[contrib] wrote {out_path}', flush=True)
    if signals_path and sig_rows:
        cols = ['split', 'kind', 'target', 'n', 'n_error'] + list(SIGNALS)
        with open(signals_path, 'w') as handle:
            handle.write(','.join(cols) + '\n')
            for row in sig_rows:
                handle.write(','.join(
                    str(row[c]) if c in ('split', 'kind', 'target', 'n', 'n_error')
                    else f'{row[c]:.6f}' for c in cols) + '\n')
        print(f'[contrib] wrote {signals_path}', flush=True)
    return rows, datasets, compare, sig_rows


def supcon_loss(z, labels, temperature):
    """Eq. 2: multi-modal supervised contrastive loss.

    z      : (M*B, D) projected modality-shared features, modalities stacked
    labels : (M*B,)   labels repeated once per modality
    Positives for i are all j != i with the same label, across modalities.
    """
    z = F.normalize(z, dim=1, eps=1e-8)
    logits = (z @ z.t()) / temperature
    n = z.size(0)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(eye, float('-inf'))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)

    positive = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
    counts = positive.sum(1)
    keep = counts > 0
    if not keep.any():
        return z.sum() * 0.0
    # masked_fill (not multiply) so the -inf diagonal does not turn into nan
    per_sample = -log_prob.masked_fill(~positive, 0.0).sum(1)[keep] / counts[keep].float()
    return per_sample.mean()


def distance_loss(specifics, shareds, unnormalized=False):
    """Eq. 3. The paper maximises ||E_s - E_c||^2, so the returned loss is its
    negative. Scaled per dimension (MSE) unless unnormalized, because the raw sum
    is O(d) and would swamp the paper's lambda_dis = 0.7.

    Returns (loss, mean squared distance) -- the distance is logged.
    """
    terms = []
    for s, c in zip(specifics, shareds):
        diff = (s - c).pow(2)
        terms.append(diff.sum(dim=1).mean() if unnormalized else diff.mean())
    dist = torch.stack(terms).mean()
    return -dist, dist


def translation_loss(specifics, shareds, order, translators, grad_target=False):
    """Eq. 4: mean over the M(M-1) ordered pairs of ||MLP_{i->j}(E^i) - E^j||^2."""
    terms = []
    for i in order:
        src = torch.cat([specifics[i], shareds[i]], dim=1)
        for j in order:
            if i == j:
                continue
            dst = torch.cat([specifics[j], shareds[j]], dim=1)
            if not grad_target:
                dst = dst.detach()
            terms.append(F.mse_loss(translators[f'{i}_to_{j}'](src), dst))
    if not terms:
        return None
    return torch.stack(terms).mean()


def simmmdg_terms(args, specifics, shareds, order, labels, sim_proj, sim_translators):
    """Weighted SimMMDG regularisers that are enabled, plus the terms to log.

    Returns (loss or None, stats dict). A term is skipped when its weight is 0 and
    Proj / the translators are None when they were not built, so --sim_dis 0 costs
    nothing beyond the (cheap, always logged) split geometry.
    """
    terms, info = [], {}

    # Always report how far the two halves have moved apart: it is what tells you
    # whether the split is doing anything, even when the loss on it is disabled.
    _, sim_dist = distance_loss([specifics[m] for m in order],
                                [shareds[m] for m in order],
                                args.sim_dis_unnormalized)
    info['sim_dist'] = sim_dist.detach()

    if sim_proj is not None:
        z = torch.cat([sim_proj[m](shareds[m]) for m in order], dim=0)
        z_labels = labels.repeat(len(order))
        sim_con = supcon_loss(z, z_labels, args.sim_temperature)
        terms.append(args.sim_con * sim_con)
        info['L_sim_con'] = sim_con.detach()

    if args.sim_dis > 0:
        sim_dis, _ = distance_loss([specifics[m] for m in order],
                                   [shareds[m] for m in order],
                                   args.sim_dis_unnormalized)
        terms.append(args.sim_dis * sim_dis)
        info['L_sim_dis'] = sim_dis.detach()

    if sim_translators is not None:
        sim_trans = translation_loss(specifics, shareds, order, sim_translators,
                                     args.sim_trans_grad_target)
        if sim_trans is not None:
            terms.append(args.sim_trans * sim_trans)
            info['L_sim_trans'] = sim_trans.detach()

    if not terms:
        return None, info
    return torch.stack(terms).sum(), info


def make_sim_projector(shared_dim, proj_dim, hidden):
    """Proj of Eq. 2: two hidden layers, output D_P."""
    return nn.Sequential(
        nn.Linear(shared_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, proj_dim))


def make_sim_translator(src_dim, dst_dim, hidden):
    """MLP_{E_i -> E_j} of Eq. 4: two hidden layers."""
    return nn.Sequential(
        nn.Linear(src_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, dst_dim))


def fixed_modality_dropout(embeddings, drop_probability):
    if not 0.0 <= drop_probability < 1.0:
        raise ValueError('modality_dropout must be in [0, 1).')
    if drop_probability == 0.0:
        return embeddings

    batch_size = embeddings[0].size(0)
    device = embeddings[0].device
    keep = torch.bernoulli(torch.full(
        (batch_size, len(embeddings)), 1.0 - drop_probability, device=device))

    # A fusion sample must contain at least one modality.
    empty_rows = keep.sum(dim=1) == 0
    if empty_rows.any():
        row_indices = empty_rows.nonzero(as_tuple=False).flatten()
        modal_indices = torch.randint(len(embeddings), (len(row_indices),), device=device)
        keep[row_indices, modal_indices] = 1.0

    return [embedding * keep[:, idx:idx + 1]
            for idx, embedding in enumerate(embeddings)]

@torch.no_grad()
def update_ema(student, ema, decay):
    student_state = student.state_dict()
    ema_state = ema.state_dict()
    for name, ema_value in ema_state.items():
        student_value = student_state[name].detach()
        if torch.is_floating_point(ema_value):
            ema_value.mul_(decay).add_(student_value, alpha=1.0 - decay)
        else:
            ema_value.copy_(student_value)

_LEAK_STATE = {'checked': False, 'last': None}

def check_gradient_leak(modules, optim):
    """--check_leak diagnostic: report parameters that received a gradient but are
    deliberately kept out of the optimizer (the "frozen" part of the backbones).

    It is called just before optim.zero_grad(), so the gradients inspected are the
    ones left behind by the previous step; the very first call only sees None and
    is skipped. It reports the first leak-free step once and then stays quiet.
    """
    optimised = {id(p) for group in optim.param_groups for p in group['params']}
    leaked, seen_any = [], False
    for name, module in modules:
        if module is None:
            continue
        for param_name, param in module.named_parameters():
            if param.grad is None:
                continue
            seen_any = True
            if id(param) not in optimised:
                leaked.append(f'{name}.{param_name}')
    if not seen_any:
        return

    if leaked:
        signature = tuple(leaked)
        if signature != _LEAK_STATE['last']:
            shown = ', '.join(leaked[:5]) + (' ...' if len(leaked) > 5 else '')
            print(f'[leak] {len(leaked)} frozen parameter(s) received a gradient: {shown}')
            _LEAK_STATE['last'] = signature
    elif not _LEAK_STATE['checked']:
        print('[leak] no frozen parameter received a gradient')
    _LEAK_STATE['checked'] = True

def git_commit_hash():
    """Commit hash of the checkout, read straight from .git (no subprocess needed)."""
    try:
        path = osp.dirname(osp.abspath(__file__))
        while True:
            git_dir = osp.join(path, '.git')
            if osp.isdir(git_dir):
                with open(osp.join(git_dir, 'HEAD')) as head_file:
                    head = head_file.read().strip()
                if head.startswith('ref:'):
                    with open(osp.join(git_dir, head[4:].strip())) as ref_file:
                        return ref_file.read().strip()
                return head
            parent = osp.dirname(path)
            if parent == path:
                return 'unknown'
            path = parent
    except OSError:
        return 'unknown'

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # Dynamic weighting controller (HAC parity: 'entropy' is the released behaviour)
    parser.add_argument('--weight_mode', default='entropy',
        choices=['entropy', 'entropy_detach', 'uniform', 'inverted', 'shuffled'])
    parser.add_argument('--check_leak', action='store_true',
        help='print "[leak] ..." lines when a parameter outside the optimizer receives a gradient')

    # Logging
    parser.add_argument('--tag', default='')               # keeps runs from overwriting each other
    parser.add_argument('--log_target_each_epoch', action='store_true', default=True,
        help='evaluate the target domain with the EMA weights after every epoch and write '
             '"tgt <domain>, <loss>, <acc>" lines (default: on; pass '
             '--no_log_target_each_epoch to skip this extra pass)')
    parser.add_argument('--no_log_target_each_epoch', dest='log_target_each_epoch',
        action='store_false', help='disable the per-epoch target-domain evaluation')
    parser.add_argument('--log_every', type=int, default=0,
        help='also write a "prog,<epoch>,<step>,<loss>,<acc>" line every N train steps (0 = off)')

    # Hyperparameters
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--bsz', type=int, default=16)
    parser.add_argument("--nepochs", type=int, default=20)
    parser.add_argument("--hidden_dim", type=int, default=2048)
    parser.add_argument('--use_dsu', action='store_true', help="Enable DSU: UNCERTAINTY MODELING FOR OUT-OF-DISTRIBUTION GENERALIZATION")
    parser.add_argument('--ema_beta', type=float, default=0.999,
        help='EMA decay (ignored with --no_ema)')
    parser.add_argument('--no_ema', action='store_true',
        help='disable the EMA shadow models: no deep copies and no EMA updates, so '
             'validation selection and the final test use the student weights directly')
    parser.add_argument('--modality_dropout', type=float, default=0.5)
    parser.add_argument('--project_out_dim', type=int, default=512)
    parser.add_argument('--alpha_modal', type=float, default=0.1)
    parser.add_argument('--alpha_domain', type=float, default=0.3)
    parser.add_argument('--weight_temperature', type=float, default=1.0)
    parser.add_argument('--cls_loss', type=float, default=1.0)
    parser.add_argument('--modal_adv_loss', type=float, default=0.1)
    parser.add_argument('--no_modal_adv', action='store_true',
        help='drop the modality-adversarial branch entirely (GRL + per-modality projectors '
             '+ modal_disc, and its loss term); the L_modal_adv/modacc_* stats are then '
             'omitted instead of being logged as zeros')
    parser.add_argument('--domain_adv_loss_local', type=float, default=0.5)
    parser.add_argument('--domain_adv_loss_global', type=float, default=0.5)

    # SimMMDG regularisers (added on top of the adversarial terms, see header)
    parser.add_argument('--use_simmmdg', action='store_true',
        help='add the SimMMDG split regularisers: supervised contrastive on the '
             'modality-shared halves (L_con) and the specific/shared distance loss '
             '(L_dis), and feed the classifier and the fusion domain head the '
             '[E_s ; E_c] fusion. The translation module is off unless '
             '--sim_use_trans is given')
    parser.add_argument('--sim_con', type=float, default=3.0,
        help='weight of L_con (paper: 3.0); 0 = skip it and do not build Proj')
    parser.add_argument('--sim_dis', type=float, default=0.7,
        help='weight of L_dis (paper: 0.7); 0 = skip it (the split geometry is '
             'still logged as sim_dist)')
    parser.add_argument('--sim_use_trans', action='store_true',
        help='also train the cross-modal translation module (Eq. 4): M(M-1) extra '
             '2x2048 MLPs. Off by default; it does not test the feature split')
    parser.add_argument('--sim_trans', type=float, default=0.1,
        help='weight of L_trans (paper: 0.1); only used with --sim_use_trans')
    parser.add_argument('--sim_temperature', type=float, default=0.1,
        help='temperature of the supervised contrastive loss (paper: 0.1)')
    parser.add_argument('--sim_proj_dim', type=int, default=128,
        help='output size D_P of Proj in L_con (paper: 128)')
    parser.add_argument('--sim_hidden', type=int, default=2048,
        help='hidden width of Proj (and of the translators with --sim_use_trans); '
             'the paper uses 2048, lower it if the extra parameters do not fit')
    parser.add_argument('--sim_dis_unnormalized', action='store_true',
        help='use the raw sum over dimensions in L_dis instead of the per-dimension '
             'mean; the raw sum is O(d) larger and will dominate the objective')
    parser.add_argument('--sim_trans_grad_target', action='store_true',
        help='let the translation targets receive gradient (default: detached)')

    # Where the fusion-level domain adversary is applied
    parser.add_argument('--adv_target', default='fused',
        choices=['fused', 'shared', 'specific', 'both'],
        help='what the fusion domain discriminator reads: the whole [E_s ; E_c] '
             'fusion (fused, the released behaviour), only the E_c halves (shared), '
             'only the E_s halves (specific), or both halves with two separate '
             'discriminators whose losses are averaged (both). The last three need '
             '--use_simmmdg')

    # DANN schedule on the fusion domain discriminator
    parser.add_argument('--dann_ramp', action='store_true',
        help='ramp the GRL coefficient of the fusion domain discriminator with '
             'lambda(p) = 2/(1+exp(-10p)) - 1 instead of the constant --alpha_domain')
    parser.add_argument('--adv_weight', type=float, default=1.0,
        help='peak value of the DANN ramp (only with --dann_ramp)')

    # Branch freezing: test whether a modality's own branch overfits the source
    parser.add_argument('--freeze_branch', default='none',
        choices=['none', 'audio', 'video', 'flow'],
        help='stop training that modality\'s branch (its backbone head and its '
             'unimodal classifier) while the rest of the model keeps training. The '
             'frozen branch still feeds the fusion; it just stops adapting. Use this '
             'to test whether the branch overfits the source and drags the target '
             'down, rather than the fusion failing to use it')
    parser.add_argument('--freeze_branch_after', type=int, default=0,
        help='epoch after which the branch freezes (0 = freeze from the start); '
             'e.g. 5 trains it for epochs 1-5 and freezes it from epoch 6, which is '
             'the early-stopping variant of the same test')

    # Post-hoc modality-contribution analysis on the best checkpoint
    parser.add_argument('--contrib_analysis', action='store_true',
        help='after the final test, measure each modality\'s contribution to the '
             'fusion loss: per-sample CE with both modalities and with each one '
             'zeroed, delta_m = CE(m zeroed) - CE(both), on the held-out source '
             'validation split AND on every target loader, grouped by source domain, '
             'class and (domain, class) with bootstrap CIs. Also reports '
             'complementarity (samples only one single-modality view gets right) and '
             'writes <log>_contrib.csv plus the per-sample '
             '<log>_contrib_samples.csv. Additionally compares the source-validation '
             'delta distributions against each target class-by-class, writing '
             '<log>_contrib_compare.csv: that comparison is the test of whether the '
             'domain shift actually changes which modality is useful')
    parser.add_argument('--contrib_bootstrap', type=int, default=2000,
        help='bootstrap resamples for the contribution CIs (0 = no CI)')
    parser.add_argument('--contrib_min_group', type=int, default=10,
        help='skip (domain, class) cells with fewer samples than this')

    # Training-time gradient conflict (the measurement a checkpoint cannot give you)
    parser.add_argument('--log_grad_cos', action='store_true',
        help='per step, log the head-level cosine between the classification gradient '
             'and each adversarial gradient (cos_<m> for their sum, cos_{modal,local,'
             'global}_<m> per adversary), the gradient norms, the domain discriminator '
             'accuracy next to the majority-domain share (dom_majority, dom_excess_*), '
             'and enc_grad_<m>: the fraction of encoder (layer4) tensors that receive '
             'any gradient -- 0.0 because train_one_step detaches the backbone, which '
             'is why this is a head-level measurement. A negative cosine is the '
             'classification/adversarial conflict GMP describes. Costs one extra '
             'backward per adversarial term plus one per modality')

    parser.add_argument("--seed", type=int, default=0)

    # Modality Settings
    parser.add_argument('--use_video', action='store_true')
    parser.add_argument('--use_audio', action='store_true')
    parser.add_argument('--use_flow', action='store_true')

    # Dataset & Path Settings
    parser.add_argument('-s','--source_domain', nargs='+', required=True)
    parser.add_argument('-t','--target_domain', nargs='+', required=True)
    parser.add_argument('--datapath', type=str, default='/path/to/EPIC/')
    parser.add_argument("--num_class", type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=2)

    # Logging & Results
    parser.add_argument("--BestEpoch", type=int, default=0)
    parser.add_argument('--BestValAcc', type=float, default=0)
    parser.add_argument('--BestTestAcc', type=float, default=0)

    # System Settings
    parser.add_argument('--gpu', type=int, default=0)

    args = parser.parse_args()
    args.num_modals = sum((args.use_video, args.use_audio, args.use_flow))
    args.num_domains = len(args.source_domain)
    args.use_ema = not args.no_ema
    args.use_modal_adv = not args.no_modal_adv
    if args.num_modals < 1:
        parser.error('At least one modality must be enabled.')
    if args.num_modals == 1:
        # A single-modality run is the control that says what a modality can reach
        # WITHOUT the other one (e.g. audio alone vs the joint run), so it is allowed.
        # Two things are degenerate with one modality and are switched off here:
        #   * the modality adversary: it is trained to tell modalities apart, and with
        #     one modality there is nothing to tell, so its CE is identically 0
        #   * modality dropout: dropping the only modality leaves an all-zero fusion
        if args.use_modal_adv:
            args.use_modal_adv = False
            print('[setup] single modality: the modality adversary is disabled '
                  '(one class, nothing to discriminate)', flush=True)
        if args.modality_dropout > 0:
            args.modality_dropout = 0.0
            print('[setup] single modality: --modality_dropout forced to 0 '
                  '(dropping the only modality would zero the fusion)', flush=True)
    if args.weight_temperature <= 0:
        parser.error('--weight_temperature must be positive.')
    if args.freeze_branch != 'none':
        enabled = {'video': args.use_video, 'audio': args.use_audio,
                   'flow': args.use_flow}[args.freeze_branch]
        if not enabled:
            parser.error(f'--freeze_branch {args.freeze_branch} but that modality '
                         f'is not enabled')
    if args.freeze_branch_after < 0:
        parser.error('--freeze_branch_after must be >= 0')
    if args.adv_target != 'fused' and not args.use_simmmdg:
        parser.error('--adv_target other than fused needs --use_simmmdg '
                     '(the halves only exist when the features are split)')

    # fix seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # load config files and checkpoint
    config_file = 'configs/recognition/slowfast/slowfast_r101_8x8x1_256e_kinetics400_rgb.py'
    checkpoint_file = 'pretrained_models/slowfast_r101_8x8x1_256e_kinetics400_rgb_20210218-0dd54025.pth'
    config_file_flow = 'configs/recognition/slowonly/slowonly_r50_8x8x1_256e_kinetics400_flow.py'
    checkpoint_file_flow = 'pretrained_models/slowonly_r50_8x8x1_256e_kinetics400_flow_20200704-6b384243.pth'

    # assign the desired device.
    device = torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_device(device)

    batch_size = args.bsz
    input_dim = 0
    embedding_dims = {}
    model_video, model_flow, model_audio = None, None, None
    cfg_video, cfg_flow = None, None

    if args.use_video:
        model_video = init_recognizer(config_file, checkpoint_file, device=device, use_frames=True)
        cfg_video = model_video.cfg
        model_video = torch.nn.DataParallel(model_video)

        v_norm = LayerNorm(2304).cuda()
        v_cls = PredHead(input_dim=2304, out_dim=args.num_class).cuda()

        input_dim += 2304
        embedding_dims['v'] = 2304

    if args.use_flow:
        model_flow = init_recognizer(config_file_flow, checkpoint_file_flow, device=device, use_frames=True)
        cfg_flow = model_flow.cfg
        model_flow = torch.nn.DataParallel(model_flow)

        f_norm = LayerNorm(2048).cuda()
        f_cls = PredHead(input_dim=2048, out_dim=args.num_class).cuda()

        input_dim += 2048
        embedding_dims['f'] = 2048

    if args.use_audio:
        audio_args = get_arguments()
        model_audio = AVENet(audio_args)
        checkpoint = torch.load("pretrained_models/vggsound_avgpool.pth.tar", map_location=device)
        model_audio.load_state_dict(checkpoint['model_state_dict'])
        model_audio = model_audio.cuda()

        a_norm = LayerNorm(512).cuda()
        a_cls = PredHead(input_dim=512, out_dim=args.num_class).cuda()

        input_dim += 512
        embedding_dims['a'] = 512

    mm_cls = PredHead(input_dim=input_dim, out_dim=args.num_class).cuda()
    modal_projectors = nn.ModuleDict({
        name: ProjectHead(dim, args.project_out_dim)
        for name, dim in embedding_dims.items()
    }).cuda()
    domain_projectors = nn.ModuleDict({
        name: ProjectHead(dim, args.project_out_dim)
        for name, dim in embedding_dims.items()
    }).cuda()
    modal_disc = Classifier(args.project_out_dim, args.num_modals).cuda()
    domain_disc = DomainClassifier(args.project_out_dim, args.num_domains).cuda()
    # One head on the whole fusion by default; with --adv_target shared/specific/both
    # the heads read half-width chunks (all embedding widths are even, so
    # sum(d)//2 == sum(d//2) and the shared/specific concatenations are that wide).
    if args.adv_target != 'fused':
        for name, dim in embedding_dims.items():
            if dim % 2:
                raise ValueError(f'--adv_target {args.adv_target} needs even embedding '
                                 f'widths, got {name}={dim}')
    domain_disc_global = nn.ModuleList([
        PredHead(input_dim=d, out_dim=args.num_domains, hidden=args.hidden_dim)
        for d in adv_head_dims(args, input_dim)]).cuda()

    # SimMMDG: Proj per modality (the shared half has half the embedding width, so
    # the input sizes differ) and, only with --sim_use_trans, one translation MLP per
    # ordered modality pair. The fusion vector keeps the full width, so mm_cls and
    # domain_disc_global are unchanged when --use_simmmdg is on.
    use_sim_trans = args.use_simmmdg and args.sim_use_trans and args.sim_trans > 0
    if args.use_simmmdg:
        for name, dim in embedding_dims.items():
            if dim % 2:
                raise ValueError(f'--use_simmmdg needs an even embedding width, got {name}={dim}')
        sim_proj = nn.ModuleDict({
            name: make_sim_projector(dim // 2, args.sim_proj_dim, args.sim_hidden)
            for name, dim in embedding_dims.items()
        }).cuda() if args.sim_con > 0 else None
        sim_translators = nn.ModuleDict({
            f'{i}_to_{j}': make_sim_translator(embedding_dims[i], embedding_dims[j],
                                               args.sim_hidden)
            for i in embedding_dims for j in embedding_dims if i != j
        }).cuda() if use_sim_trans else None
    else:
        sim_proj, sim_translators = None, None

    # create save file
    if len(args.source_domain) == 1:
        model_dir_base = "models/JAT/single_source"
        if not os.path.exists(model_dir_base):
            os.makedirs(model_dir_base)
        log_dir_base = "results/JAT/single_source"
        if not os.path.exists(log_dir_base):
            os.makedirs(log_dir_base)
    elif len(args.source_domain) == 2:
        model_dir_base = "models/JAT/multi_source"
        if not os.path.exists(model_dir_base):
            os.makedirs(model_dir_base)
        log_dir_base = "results/JAT/multi_source"
        if not os.path.exists(log_dir_base):
            os.makedirs(log_dir_base)
    else:
        raise ValueError("create file fail!")

    dir_name = []
    if args.use_video:
        dir_name.append('video')
    if args.use_flow:
        dir_name.append('flow')
    if args.use_audio:
        dir_name.append('audio')
    dir_name = '_'.join(dir_name)

    model_dir = osp.join(model_dir_base, dir_name)
    if not os.path.exists(model_dir):
        os.mkdir(model_dir)
    log_dir = osp.join(log_dir_base, dir_name)
    if not os.path.exists(log_dir):
        os.mkdir(log_dir)
    tag = f"_{args.tag}" if args.tag else ""
    model_path = osp.join(model_dir, f"{args.source_domain}_to_{args.target_domain}_seed{args.seed}{tag}.pt")
    log_path = osp.join(log_dir, f"{args.source_domain}_to_{args.target_domain}_seed{args.seed}{tag}.csv")
    stats_path = log_path.replace('.csv', '_stats.csv')

    criterion = nn.CrossEntropyLoss()

    params = (list(mm_cls.parameters())
              + list(domain_projectors.parameters())
              + list(domain_disc.parameters()) + list(domain_disc_global.parameters()))
    if args.use_modal_adv:
        # --no_modal_adv removes these from the optimizer as well, so the setup line
        # reports the parameters that actually train.
        params = params + list(modal_projectors.parameters()) + list(modal_disc.parameters())
    if args.use_simmmdg:
        # sim_proj / sim_translators are None when the corresponding term is off
        for module in (sim_proj, sim_translators):
            if module is not None:
                params = params + list(module.parameters())
    # The encoders, per modality, for the --log_grad_cos measurement. Only the
    # fine-tuned layer4 blocks take gradients, so those are the encoders here.
    encoder_params = {}
    if args.use_video:
        encoder_params['v'] = (list(model_video.module.backbone.fast_path.layer4.parameters())
                               + list(model_video.module.backbone.slow_path.layer4.parameters()))
    if args.use_flow:
        encoder_params['f'] = list(model_flow.module.backbone.layer4.parameters())
    if args.use_audio:
        encoder_params['a'] = list(model_audio.audnet.layer4.parameters())

    # Everything else in each modality's own model: in this script that is the head
    # that get_predict runs, because train_one_step detaches the backbone features.
    # Measuring at both levels is what shows WHERE the conflict happens.
    path_params = {}
    if args.use_video:
        path_params['v'] = list(model_video.module.backbone.parameters())
    if args.use_flow:
        path_params['f'] = list(model_flow.module.backbone.parameters())
    if args.use_audio:
        path_params['a'] = list(model_audio.audnet.parameters())

    # A whole branch: the modality's backbone parameters plus its unimodal classifier.
    # --freeze_branch switches these off, leaving the fusion and the other branch to
    # keep training on a fixed version of this modality.
    branch_params = {}
    branch_modules = {}
    if args.use_video:
        branch_params['video'] = (list(model_video.module.backbone.parameters())
                                  + list(v_cls.parameters()))
        branch_modules['video'] = (model_video, v_cls)
    if args.use_flow:
        branch_params['flow'] = (list(model_flow.module.backbone.parameters())
                                 + list(f_cls.parameters()))
        branch_modules['flow'] = (model_flow, f_cls)
    if args.use_audio:
        branch_params['audio'] = (list(model_audio.audnet.parameters())
                                  + list(a_cls.parameters()))
        branch_modules['audio'] = (model_audio, a_cls)

    def freeze_branch(name):
        """Freeze a branch: no gradient, and eval mode.

        Eval mode is part of freezing, not a detail: PredHead contains Dropout(0.5),
        so a head with frozen weights left in train() would still give different
        predictions on every batch, and the frozen branch would look like it was
        still adapting. Freezing makes the function it computes constant.
        """
        set_branch_trainable(branch_params[name], False)
        for module in branch_modules[name]:
            if module is not None:
                module.eval()

    if args.use_video:
        params = params + list(model_video.module.backbone.fast_path.layer4.parameters()) + list(model_video.module.backbone.slow_path.layer4.parameters()) + list(v_cls.parameters())
    if args.use_flow:
        params = params + list(model_flow.module.backbone.layer4.parameters()) + list(f_cls.parameters())
    if args.use_audio:
        params = params + list(model_audio.audnet.layer4.parameters()) + list(a_cls.parameters())

    optim = torch.optim.Adam(params, lr=args.lr, weight_decay=1e-4)
    ema_state = f'on (beta {args.ema_beta})' if args.use_ema else 'off'
    # --freeze_branch with --freeze_branch_after 0: frozen for the whole run
    if args.freeze_branch != 'none' and args.freeze_branch_after == 0:
        freeze_branch(args.freeze_branch)
        print(f'[setup] --freeze_branch {args.freeze_branch}: that branch is frozen for '
              f'the whole run; it still feeds the fusion, it just never adapts',
              flush=True)
    print(f'[setup] optimising {sum(p.numel() for p in params)} parameters '
          f'in {len(params)} tensors; modalities={args.num_modals}, '
          f'domains={args.num_domains}, ema={ema_state}, '
          f'modal_adv={"on" if args.use_modal_adv else "off"}', flush=True)
    if args.use_simmmdg:
        n_sim = sum(sum(p.numel() for p in module.parameters())
                    for module in (sim_proj, sim_translators) if module is not None)
        lam_note = (f'DANN ramp to {args.adv_weight:g}' if args.dann_ramp
                    else f'constant {args.alpha_domain:g}')
        print(f'[setup] --use_simmmdg: +{n_sim} parameters; con={args.sim_con:g}'
              f'{" (Proj built)" if sim_proj is not None else " (no Proj)"}, '
              f'dis={args.sim_dis:g}, trans={args.sim_trans:g}'
              f'{" (translators built)" if sim_translators is not None else " (off)"}, '
              f'tau={args.sim_temperature:g}, fusion domain GRL = {lam_note}', flush=True)
    if args.adv_target != 'fused':
        dims = [h.enc_net[0].in_features for h in domain_disc_global]
        print(f'[setup] --adv_target {args.adv_target}: '
              f'{len(dims)} fusion discriminator(s) over widths {dims}, '
              f'losses averaged', flush=True)
    if not args.use_ema:
        print('[setup] --no_ema: no shadow copies, no EMA updates; validation '
              'selection, the per-epoch tgt pass and the final test all use the '
              'student weights', flush=True)
    if not args.use_modal_adv:
        print('[setup] --no_modal_adv: modality-adversarial branch removed; the loss is '
              'fusion + weighted unimodal only (plus the domain terms when there are '
              '2+ source domains)', flush=True)

    BestLoss = float("inf")
    BestEpoch = args.BestEpoch
    BestValAcc = args.BestValAcc
    BestTestAcc = args.BestTestAcc

    train_dataset = EPICDOMAIN(split='train', domain=args.source_domain, cfg=cfg_video, cfg_flow=cfg_flow, datapath=args.datapath, use_video=args.use_video, use_flow=args.use_flow, use_audio=args.use_audio)
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, num_workers=args.num_workers, shuffle=True, pin_memory=True, drop_last=True)
    validate_dataset = EPICDOMAIN(split='test', domain=args.source_domain, cfg=cfg_video, cfg_flow=cfg_flow, datapath=args.datapath, use_video=args.use_video, use_flow=args.use_flow, use_audio=args.use_audio)
    validate_dataloader = torch.utils.data.DataLoader(validate_dataset, batch_size=batch_size, num_workers=args.num_workers, shuffle=False, pin_memory=True, drop_last=False)

    # One loader per target domain, built exactly like the final test pass.
    target_loaders = {}
    for target_name in args.target_domain:
        target_dataset = EPICDOMAIN(split='test', source=False, domain=[target_name], cfg=cfg_video, cfg_flow=cfg_flow, datapath=args.datapath, use_video=args.use_video, use_flow=args.use_flow, use_audio=args.use_audio)
        target_loaders[target_name] = torch.utils.data.DataLoader(target_dataset, batch_size=batch_size, num_workers=args.num_workers, shuffle=False, pin_memory=True, drop_last=False)

    dataloaders = {'train': train_dataloader, 'val': validate_dataloader}
    if args.log_target_each_epoch:
        for target_name, loader in target_loaders.items():
            dataloaders[f'tgt:{target_name}'] = loader
    print('[setup] batches: ' + ', '.join(f'{s}={len(d)}' for s, d in dataloaders.items())
          + f'; log -> {log_path}', flush=True)

    with open(log_path, "w") as f, open(stats_path, "w") as stats_f:
        f.write(f"# git_commit {git_commit_hash()}\n")
        f.write(f"# args {vars(args)}\n")
        if args.freeze_branch != 'none' and args.freeze_branch_after == 0:
            # the from-start freeze happens in setup, before this file is open; record
            # it here so every frozen cell can be found by the same grep
            f.write('freeze {}, epoch 1, after 0\n'.format(args.freeze_branch))
        f.flush()

        # ema model
        # With --no_ema the "ema" handles are the student modules themselves; every
        # evaluation path then runs the current weights, the way the released code
        # evaluates the EMA ones.
        if args.use_video:
            model_video_ema = copy.deepcopy(model_video) if args.use_ema else model_video
            model_video_ema.eval()
        else:
            model_video_ema = None
        if args.use_flow:
            model_flow_ema = copy.deepcopy(model_flow) if args.use_ema else model_flow
            model_flow_ema.eval()
        else:
            model_flow_ema = None
        if args.use_audio:
            model_audio_ema = copy.deepcopy(model_audio) if args.use_ema else model_audio
            model_audio_ema.eval()
        else:
            model_audio_ema = None
        mm_cls_ema = copy.deepcopy(mm_cls) if args.use_ema else mm_cls
        mm_cls_ema.eval()
        # The unimodal classifiers get EMA copies too. Without them they would be
        # student weights evaluated on EMA embeddings, which is not the distribution
        # they were trained on; with them, every evaluation path (fused and unimodal)
        # runs EMA weights on EMA features, so acc_uni_<m> is directly comparable to
        # acc_ema and to the fused acc_no_<m> in the contrib pass.
        v_cls_ema = (copy.deepcopy(v_cls) if args.use_ema and args.use_video else v_cls) \
            if args.use_video else None
        f_cls_ema = (copy.deepcopy(f_cls) if args.use_ema and args.use_flow else f_cls) \
            if args.use_flow else None
        a_cls_ema = (copy.deepcopy(a_cls) if args.use_ema and args.use_audio else a_cls) \
            if args.use_audio else None
        for _head in (v_cls_ema, f_cls_ema, a_cls_ema):
            if _head is not None:
                _head.eval()
        # Per-modality classifiers: their accuracy is the "trained on this modality
        # alone" baseline the fused head has to be compared against.
        uni_heads = {}
        if args.use_video:
            uni_heads['v'] = v_cls_ema
        if args.use_flow:
            uni_heads['f'] = f_cls_ema
        if args.use_audio:
            uni_heads['a'] = a_cls_ema
        # iteration
        for epoch_i in range(1, args.nepochs+1):
            if (args.freeze_branch != 'none' and args.freeze_branch_after > 0
                    and epoch_i == args.freeze_branch_after + 1):
                # early-stop variant: the branch trained for epochs 1..N, now fixed
                set_branch_trainable(branch_params[args.freeze_branch], False)
                freeze_branch(args.freeze_branch)
                print(f'[setup] --freeze_branch_after {args.freeze_branch_after}: '
                      f'freezing the {args.freeze_branch} branch from epoch {epoch_i}',
                      flush=True)
                f.write('freeze {}, epoch {}, after {}\n'.format(
                    args.freeze_branch, epoch_i, args.freeze_branch_after))
                f.flush()
            print("Epoch: %02d" % epoch_i, flush=True)
            acc_stats = StatAcc()
            epoch_metrics = {}
            for split in dataloaders:
                is_train = split == 'train'
                is_val = split == 'val'
                acc = 0
                count = 0
                total_loss = 0
                acc_ema = 0
                uni_acc = {}
                uni_loss_sum = {}
                print(f'{split}: {len(dataloaders[split])} batches', flush=True)
                mm_cls.train(is_train)
                modal_projectors.train(is_train)
                domain_projectors.train(is_train)
                modal_disc.train(is_train)
                domain_disc.train(is_train)
                domain_disc_global.train(is_train)
                if args.use_video:
                    model_video.train(is_train)
                if args.use_flow:
                    model_flow.train(is_train)
                if args.use_audio:
                    model_audio.train(is_train)
                # A frozen branch stays in eval mode even during the training split,
                # otherwise its Dropout would make it look like it was still adapting.
                if args.freeze_branch != 'none' and (
                        args.freeze_branch_after == 0
                        or epoch_i > args.freeze_branch_after):
                    for module in branch_modules[args.freeze_branch]:
                        if module is not None:
                            module.eval()
                with tqdm(total=len(dataloaders[split]), desc=f'e{epoch_i} {split}',
                          dynamic_ncols=True, leave=False, mininterval=1.0) as pbar:
                    for step_index, (clip, flow, spectrogram, labels, domain_labels) in enumerate(dataloaders[split]):
                        batch_count = labels.size(0)
                        uni = {}          # per-batch unimodal predictions (eval splits only)
                        uni_loss = {}
                        if is_train:
                            progress = ((epoch_i - 1)
                                        + step_index / max(len(dataloaders[split]), 1)) / args.nepochs
                            predict1, loss, stats = train_one_step(
                                clip, flow, spectrogram, labels, domain_labels, args,
                                model_video, model_flow, model_audio, mm_cls,
                                criterion, optim,
                                sim_proj=sim_proj, sim_translators=sim_translators,
                                progress=progress, encoder_params=encoder_params,
                                path_params=path_params)
                            acc_stats.add(stats)
                            if args.use_ema:
                                if args.use_video:
                                    update_ema(model_video, model_video_ema, args.ema_beta)
                                if args.use_flow:
                                    update_ema(model_flow, model_flow_ema, args.ema_beta)
                                if args.use_audio:
                                    update_ema(model_audio, model_audio_ema, args.ema_beta)
                                update_ema(mm_cls, mm_cls_ema, args.ema_beta)
                                if v_cls_ema is not None and v_cls_ema is not v_cls:
                                    update_ema(v_cls, v_cls_ema, args.ema_beta)
                                if f_cls_ema is not None and f_cls_ema is not f_cls:
                                    update_ema(f_cls, f_cls_ema, args.ema_beta)
                                if a_cls_ema is not None and a_cls_ema is not a_cls:
                                    update_ema(a_cls, a_cls_ema, args.ema_beta)
                        elif is_val:
                            predict1, loss, predict1_ema, loss_ema, uni, uni_loss = validate_one_step(clip, flow, spectrogram, labels, args, model_video, model_flow, model_audio, mm_cls, model_video_ema, model_flow_ema, model_audio_ema, mm_cls_ema, criterion, uni_heads=uni_heads)
                            _, predict_ema = torch.max(predict1_ema.detach().cpu(), dim=1)
                            acc_ema += int((predict_ema == labels).sum().item())
                        else:
                            # --log_target_each_epoch: target-domain diagnostic pass with the
                            # EMA weights the final test will use; never used for selection
                            predict1, loss, uni, uni_loss = test_one_step(clip, flow, spectrogram, labels, args, model_video_ema, model_flow_ema, model_audio_ema, mm_cls_ema, criterion, uni_heads=uni_heads)

                        for name, logits in uni.items():
                            hits = int((logits.argmax(1).detach().cpu() == labels).sum().item())
                            uni_acc[name] = uni_acc.get(name, 0) + hits
                        for name, value in uni_loss.items():
                            uni_loss_sum[name] = (uni_loss_sum.get(name, 0.0)
                                                  + value.item() * labels.size(0))

                        total_loss += loss.item() * batch_count
                        _, predict = torch.max(predict1.detach().cpu(), dim=1)
                        acc += int((predict == labels).sum().item())
                        count += predict1.size(0)
                        pbar.set_postfix_str("Average loss: {:.4f}, Accuracy: {:.4f}".format(total_loss / float(count), acc / float(count)))
                        pbar.update()
                        if is_train and args.log_every and step_index % args.log_every == 0:
                            # --log_every heartbeat: the per-split line is only written when a
                            # whole split finishes, which can take many minutes per epoch.
                            f.write("prog, {}, {}, {:.6f}, {:.6f}\n".format(
                                epoch_i, step_index, total_loss / float(count), acc / float(count)))
                            f.flush()

                split_loss = total_loss / float(count) if count else float('nan')
                split_acc = acc / float(count) if count else float('nan')
                epoch_metrics[split] = {'loss': split_loss, 'acc': split_acc}
                split_uni = {name: hits / float(count) if count else float('nan')
                             for name, hits in uni_acc.items()}
                if split_uni:
                    epoch_metrics[split]['uni'] = split_uni
                split_uni_loss = {name: total / float(count) if count else float('nan')
                                  for name, total in uni_loss_sum.items()}
                if split_uni_loss:
                    epoch_metrics[split]['uni_loss'] = split_uni_loss
                if is_val:
                    split_acc_ema = acc_ema / float(count) if count else 0.0
                    epoch_metrics[split]['acc_ema'] = split_acc_ema

                    currentvalAcc = split_acc_ema
                    if currentvalAcc >= BestValAcc:
                        BestLoss = split_loss
                        BestEpoch = epoch_i
                        BestValAcc = currentvalAcc
                        save = {
                            'BestEpoch': BestEpoch,
                            'BestValAcc': BestValAcc,
                            # False means the *_ema_state_dict entries hold the student
                            # weights (see --no_ema); keep the keys so loading is uniform.
                            'ema_enabled': args.use_ema,
                        }
                        save['mm_cls_ema_state_dict'] = mm_cls_ema.state_dict()
                        # The unimodal classifiers are not part of the fused pipeline,
                        # but their accuracy is the "trained on this modality alone"
                        # baseline the fused head is judged against, so both the student
                        # and the EMA copy belong in the checkpoint.
                        if args.use_video:
                            save['v_cls_state_dict'] = v_cls.state_dict()
                            save['v_cls_ema_state_dict'] = v_cls_ema.state_dict()
                        if args.use_flow:
                            save['f_cls_state_dict'] = f_cls.state_dict()
                            save['f_cls_ema_state_dict'] = f_cls_ema.state_dict()
                        if args.use_audio:
                            save['a_cls_state_dict'] = a_cls.state_dict()
                            save['a_cls_ema_state_dict'] = a_cls_ema.state_dict()
                        if args.use_video:
                            save['model_video_ema_state_dict'] = model_video_ema.state_dict()
                        if args.use_flow:
                            save['model_flow_ema_state_dict'] = model_flow_ema.state_dict()
                        if args.use_audio:
                            save['model_audio_ema_state_dict'] = model_audio_ema.state_dict()
                        if args.use_simmmdg:
                            # not used at inference, kept so the checkpoint documents
                            # the SimMMDG heads (and supports Eq. 9 later)
                            if sim_proj is not None:
                                save['sim_proj_state_dict'] = sim_proj.state_dict()
                            if sim_translators is not None:
                                save['sim_translators_state_dict'] = sim_translators.state_dict()
                        torch.save(save, model_path)

                if is_train:
                    f.write(f"epoch {epoch_i}\n")
                    f.write("{:5}, {}, {}\n".format(split, split_loss, split_acc))
                    if acc_stats.rows:
                        keys, mean, std = acc_stats.summary()
                        if epoch_i == 1:
                            stats_f.write('epoch,' + ','.join(keys) + ','
                                          + ','.join(k + '_std' for k in keys) + '\n')
                        stats_f.write(f'{epoch_i},' + ','.join(f'{v:.5f}' for v in mean + std) + '\n')
                        stats_f.flush()
                        if args.log_grad_cos:
                            table = dict(zip(keys, mean))
                            parts = []
                            for name in ('v', 'a', 'f'):
                                if f'cos_{name}' not in table:
                                    continue
                                detail = ' '.join(
                                    f'{term}={table[f"cos_{term}_{name}"]:+.2f}'
                                    for term in ('modal', 'local', 'global')
                                    if f'cos_{term}_{name}' in table
                                    and table[f'gnorm_{term}_{name}'] > 0)
                                parts.append(
                                    f'cos_{name}={table[f"cos_{name}"]:+.3f}'
                                    + (f'({detail})' if detail else '')
                                    + f' enc={table[f"enc_grad_{name}"]:.2f}')
                            if parts:
                                print(f'[cos epoch {epoch_i:02d}] ' + ' | '.join(parts),
                                      flush=True)
                elif is_val:
                    f.write("{:5}, {}, {}, {}\n".format(split, split_loss, split_acc, split_acc_ema))
                else:
                    f.write("tgt {}, {}, {}\n".format(split[len('tgt:'):], split_loss, split_acc))
                if split_uni:
                    # the per-modality classifiers' own accuracy: compare with the
                    # fused acc for this split, and with acc_no_<m> in the contrib pass
                    f.write("uni {}, {}\n".format(
                        split, ', '.join(f'{name} {value:.4f}'
                                         for name, value in sorted(split_uni.items()))))
                if split_uni_loss:
                    # held-out CE of those heads: rising across epochs while tracc_<m>
                    # (in the stats csv) keeps rising is the overfitting signature
                    f.write("uni_loss {}, {}\n".format(
                        split, ', '.join(f'{name} {value:.4f}'
                                         for name, value in sorted(split_uni_loss.items()))))
                f.flush()

            summary = []
            for split, metrics in epoch_metrics.items():
                text = f"{split} loss={metrics['loss']:.4f} acc={metrics['acc']:.4f}"
                if 'acc_ema' in metrics:
                    text += f" acc_ema={metrics['acc_ema']:.4f}"
                if 'uni' in metrics:
                    text += ' uni[' + ' '.join(
                        f'{name}={value:.3f}'
                        for name, value in sorted(metrics['uni'].items())) + ']'
                if 'uni_loss' in metrics:
                    text += ' uniL[' + ' '.join(
                        f'{name}={value:.3f}'
                        for name, value in sorted(metrics['uni_loss'].items())) + ']'
                summary.append(text)
            print(f'[epoch {epoch_i:02d}] ' + ' | '.join(summary), flush=True)
            print('BestEpoch ', BestEpoch, '| BestValAcc ', BestValAcc, flush=True)

        f.write("BestEpoch,{},BestLoss,{},BestValAcc,{} \n".format(BestEpoch, BestLoss, BestValAcc))
        f.flush()

        # load best model
        ckt = torch.load(model_path)
        mm_cls_ema.load_state_dict(ckt['mm_cls_ema_state_dict'])
        if args.use_video:
            model_video_ema.load_state_dict(ckt['model_video_ema_state_dict'])
        if args.use_flow:
            model_flow_ema.load_state_dict(ckt['model_flow_ema_state_dict'])
        if args.use_audio:
            model_audio_ema.load_state_dict(ckt['model_audio_ema_state_dict'])
        # The unimodal heads are evaluated on EMA features, so restore their EMA copies.
        # Student copies stay as they are: they are only used for training.
        for key, head in ((('v_cls_ema_state_dict'), v_cls_ema),
                          (('f_cls_ema_state_dict'), f_cls_ema),
                          (('a_cls_ema_state_dict'), a_cls_ema)):
            if head is not None and key in ckt:
                head.load_state_dict(ckt[key])

        # test
        print('test', flush=True)
        # With EMA on these are the shadow models (always eval); with --no_ema they are
        # the student modules, which the loop left in train() mode for the last split.
        for eval_model in (mm_cls_ema, model_video_ema, model_flow_ema, model_audio_ema):
            if eval_model is not None:
                eval_model.eval()
        for target_name, loader in target_loaders.items():
            acc = 0
            count = 0
            total_loss = 0
            uni_acc = {}
            uni_loss_sum = {}
            with tqdm(total=len(loader), desc=f'test {target_name}', dynamic_ncols=True,
                      leave=False, mininterval=1.0) as pbar:
                for (clip, flow, spectrogram, labels, _) in loader:
                    predict1, loss, uni, uni_loss = test_one_step(clip, flow, spectrogram, labels, args, model_video_ema, model_flow_ema, model_audio_ema, mm_cls_ema, criterion, uni_heads=uni_heads)
                    for name, logits in uni.items():
                        hits = int((logits.argmax(1).detach().cpu() == labels).sum().item())
                        uni_acc[name] = uni_acc.get(name, 0) + hits
                    for name, value in uni_loss.items():
                        uni_loss_sum[name] = (uni_loss_sum.get(name, 0.0)
                                              + value.item() * labels.size(0))

                    total_loss += loss.item() * labels.size(0)
                    _, predict = torch.max(predict1.detach().cpu(), dim=1)

                    acc += int((predict == labels).sum().item())
                    count += predict1.size(0)
                    pbar.set_postfix_str(
                        "Average loss: {:.4f}, Current loss: {:.4f}, Accuracy: {:.4f}".format(total_loss / float(count),
                                                                                                loss.item(),
                                                                                                acc / float(count)))
                    pbar.update()

            test_loss = total_loss / float(count) if count else float('nan')
            test_acc = acc / float(count) if count else float('nan')
            print(f'Test {target_name} loss={test_loss:.4f} acc={test_acc:.4f}', flush=True)
            f.write("test {}, {}, {}\n".format(target_name, test_loss, test_acc))
            if uni_acc:
                uni_line = ', '.join(f'{name} {hits / float(count):.4f}'
                                     for name, hits in sorted(uni_acc.items()))
                print(f'Test {target_name} unimodal heads (trained on that modality '
                      f'alone): {uni_line}', flush=True)
                f.write("uni_tgt {}, {}\n".format(target_name, uni_line))
            if uni_loss_sum:
                loss_line = ', '.join(f'{name} {total / float(count):.4f}'
                                      for name, total in sorted(uni_loss_sum.items()))
                f.write("uni_loss_tgt {}, {}\n".format(target_name, loss_line))
                print(f'Test {target_name} unimodal heads held-out CE: {loss_line}',
                      flush=True)
            f.flush()

        # ---- post-hoc modality contribution on the same (best) checkpoint ----
        if args.contrib_analysis:
            contrib_path = log_path.replace('.csv', '_contrib.csv')
            samples_path = log_path.replace('.csv', '_contrib_samples.csv')
            compare_path = log_path.replace('.csv', '_contrib_compare.csv')
            signals_path = log_path.replace('.csv', '_contrib_signals.csv')
            print(f'[contrib] best checkpoint: epoch {BestEpoch}, '
                  f'val acc {BestValAcc:.4f}', flush=True)
            contrib_splits = [('source_val', validate_dataloader,
                               {i: n for i, n in enumerate(args.source_domain)})]
            for target_name, loader in target_loaders.items():
                contrib_splits.append((f'target:{target_name}', loader, {0: target_name}))
            rows, datasets, compare, sig_rows = contribution_pass(
                args, contrib_splits,
                (model_video_ema, model_flow_ema, model_audio_ema), mm_cls_ema,
                bootstrap=args.contrib_bootstrap,
                min_group=args.contrib_min_group,
                out_path=contrib_path, samples_path=samples_path,
                compare_path=compare_path, signals_path=signals_path,
                uni_heads=uni_heads)
            for data in datasets:
                overall = next((r for r in rows if r['split'] == data['split']
                                and r['scope'] == 'overall'), None)
                if overall is not None:
                    f.write('contrib {}, {}, ce_both {:.5f}, '.format(
                        data['split'], overall['n'], overall['ce_both']))
                    for m in fusion_order_for(args):
                        f.write('delta_{} {:.5f} [{:.5f},{:.5f}], '.format(
                            m, overall[f'delta_{m}'], overall[f'delta_{m}_lo'],
                            overall[f'delta_{m}_hi']))
                    f.write('\n')
                for comp in complementarity(data):
                    f.write('contrib_comp {}, {}/{}, {}, {}, {}, {}, {}\n'.format(
                        data['split'], comp['a'], comp['b'], comp['n'],
                        comp['both_right'], comp['only_a'], comp['only_b'],
                        comp['neither']))
                uni = data.get('uni_correct') or {}
                if uni:
                    parts = []
                    for m in fusion_order_for(args):
                        if m in uni:
                            parts.append('fused_no_{} {:.5f}, head_{} {:.5f}'.format(
                                m, data['correct'][m].mean(), m, uni[m].mean()))
                    f.write('contrib_uni {}, fused_acc {:.5f}, {}\n'.format(
                        data['split'], data['correct'][None].mean(),
                        ', '.join(parts)))
                for row in compare:
                    if row['scope'] != 'overall' or row['cmp_split'] != data['split']:
                        continue
                    f.write('contrib_shift {}->{}, {}, diff {:.5f} [{:.5f},{:.5f}], '
                            'share<0 {:.4f}->{:.4f}, ks {:.4f}, w1 {:.4f}\n'.format(
                                row['ref_split'], row['cmp_split'], row['modality'],
                                row['diff'], row['diff_lo'], row['diff_hi'],
                                row['share_neg_ref'], row['share_neg_cmp'],
                                row['ks'], row['w1']))
                for row in sig_rows:
                    if row['split'] != data['split']:
                        continue
                    f.write('contrib_signal {}, {}, {}, n {}, n_err {}, '.format(
                        row['split'], row['kind'], row['target'], row['n'],
                        row['n_error']))
                    f.write(', '.join('{} {:.4f}'.format(s, row[s]) for s in SIGNALS))
                    f.write('\n')
                f.flush()

        print('Checkpoint kept at', model_path, flush=True)
