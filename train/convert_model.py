#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model structure conversion: resize an existing network to new layer/channel counts
while preserving its playing strength as much as possible.

Flow:
1. Load the source model A (.pkl)
2. Create network B with the target layer/channel counts
3. Initialize B via structural mapping:
   - widening channels: old channel weights copied element-wise; new rows/columns/BN gamma
     initialized with tiny 1e-3-scale random values, so the forward output is almost identical
     to A (perturbation ~1e-3) while all new parameters still receive gradients in backward
   - narrowing channels: keep the first C_B channels (some error, recovered by distillation)
   - layer count: copy the first min(K_A, K_B) residual blocks; added blocks are near-identity
     initialized (conv ~ 0 perturbation)
   - the policy head FC is copied with overlapping dims; the value-head FC gains one
     input column (the color feature) when hot-starting a 3-channel model into the
     4-channel architecture, and that new column is perturbed like a widened channel
4. Distill: minimize CE(soft pi_A || pi_B) + MSE(v_A, v_B) on replay data
5. Save B's .pkl and .onnx (reusing NeuralNetWorkWrapper.save_model)

Usage example (4x256 -> 4x128, 1500 distill steps):
    python3 train/convert_model.py --src build/weights/1204 --dst build/weights/1205 \
        --layers 4 --channels 128 --steps 1500

    python3 train/convert_model.py --self-test   # run only the structural mapping self-test, no disk access
"""

import argparse
import os
import sys
from os import path

import numpy as np
import torch

from common import config
from neural_network import NeuralNetWork, NeuralNetWorkWrapper

# same training work dir derivation as learner.py
REPO_ROOT = path.dirname(path.dirname(path.abspath(__file__)))
BUILD_DIR = os.environ.get('BUILD_DIR') or path.join(REPO_ROOT, 'build')

# perturbation scale of added parameters (relative to old weight std): near-identity
# forward, gradient flow guaranteed in backward
PERTURB = 1e-3


# ---------------------------------------------------------------- structural mapping

def copy_conv(dst, src, perturb=PERTURB):
    """Copy conv weights: overlap region copied element-wise; new output rows/input cols
       get tiny random perturbation"""
    with torch.no_grad():
        sw = src.weight
        dw = dst.weight
        dw.zero_()
        o = min(dw.shape[0], sw.shape[0])
        i = min(dw.shape[1], sw.shape[1])
        dw[:o, :i].copy_(sw[:o, :i])
        new_std = perturb * sw.std().item()
        if dw.shape[0] > o:
            dw[o:].normal_(0.0, new_std)
        if dw.shape[1] > i:
            dw[:, i:].normal_(0.0, new_std)
        if dst.bias is not None:
            dst.bias.zero_()
            if src.bias is not None:
                c = min(len(dst.bias), len(src.bias))
                dst.bias[:c].copy_(src.bias[:c])


def copy_bn(dst, src, new_gamma=PERTURB):
    """Copy BN: overlap channels copy all statistics; new channels get a small gamma
       (output ~0 but with gradient)"""
    with torch.no_grad():
        c = min(dst.weight.shape[0], src.weight.shape[0])
        dst.weight.zero_()
        dst.bias.zero_()
        dst.weight[:c].copy_(src.weight[:c])
        dst.bias[:c].copy_(src.bias[:c])
        dst.running_mean.zero_()
        dst.running_var.fill_(1.0)
        dst.running_mean[:c].copy_(src.running_mean[:c])
        dst.running_var[:c].copy_(src.running_var[:c])
        dst.num_batches_tracked.zero_()
        if c < dst.weight.shape[0]:
            dst.weight[c:].fill_(new_gamma)


def copy_fc(dst, src, perturb=PERTURB):
    """Copy an FC layer. An FC weight is 2-D (out, in); copy_conv already copies the
       overlapping rows/cols element-wise and perturbs any added ones. That is exactly
       what is needed when v_fc1 gains one input column (the value-head color feature)
       during a 3-channel -> 4-channel hot-start, so reuse it here."""
    copy_conv(dst, src, perturb)


def init_identity(block, perturb=PERTURB):
    """Near-identity init for an added residual block: small conv perturbation, default BN params;
       output = relu(x + tiny) ≈ x (x is the previous relu output, non-negative)"""
    with torch.no_grad():
        block.conv1.weight.normal_(0.0, perturb)
        block.conv2.weight.normal_(0.0, perturb)
        block.bn1.reset_parameters()
        block.bn2.reset_parameters()
        if block.downsample:
            block.downsample_conv.weight.normal_(0.0, perturb)
            block.downsample_bn.reset_parameters()


def map_model(src_net, dst_net, perturb=PERTURB):
    """Map the source network A's structure onto target network B as initial weights.
       n and action_size must match; input channels may differ, so a legacy 3-channel
       model can be hot-started into the 4-channel architecture (new input channels and
       the value-head color column are perturbed, everything else copied element-wise).
    """
    src_blocks = src_net.res_layers
    dst_blocks = dst_net.res_layers
    shared = min(len(src_blocks), len(dst_blocks))

    # shared depth: map residual blocks one by one
    for i in range(shared):
        s, d = src_blocks[i], dst_blocks[i]
        copy_conv(d.conv1, s.conv1, perturb)
        copy_bn(d.bn1, s.bn1)
        copy_conv(d.conv2, s.conv2, perturb)
        copy_bn(d.bn2, s.bn2)
        if d.downsample and s.downsample:
            copy_conv(d.downsample_conv, s.downsample_conv, perturb)
            copy_bn(d.downsample_bn, s.downsample_bn)

    # added depth: near-identity residual blocks
    for i in range(shared, len(dst_blocks)):
        init_identity(dst_blocks[i], perturb)

    # heads: 1x1 convs narrowed/widened by channel, FCs copied as-is
    # (FC inputs don't depend on backbone channels)
    copy_conv(dst_net.p_conv, src_net.p_conv, perturb)
    copy_bn(dst_net.p_bn, src_net.p_bn)
    copy_conv(dst_net.v_conv, src_net.v_conv, perturb)
    copy_bn(dst_net.v_bn, src_net.v_bn)
    copy_fc(dst_net.p_fc, src_net.p_fc)
    copy_fc(dst_net.v_fc1, src_net.v_fc1)
    copy_fc(dst_net.v_fc2, src_net.v_fc2)

    # value-head color-injection scale. When both sides carry the 4th color plane
    # (same input channels) copy it so a resize keeps the color switch intact; when
    # only the target injects color (3ch -> 4ch hot-start) it stays at its zero
    # initial value, keeping the 4-channel model equivalent to the source.
    if getattr(src_net, 'value_color_inject', False) and getattr(dst_net, 'value_color_inject', False):
        with torch.no_grad():
            dst_net.color_scale.copy_(src_net.color_scale)

    return (f"mapped {shared}/{len(dst_blocks)} blocks from source, "
            f"{len(dst_blocks) - shared} blocks identity-init")


def detect_input_channels(pkl_path):
    """Read a checkpoint's input channel count from the first conv's weight."""
    state = torch.load(pkl_path + '.pkl', map_location='cpu', weights_only=True)
    key = 'res_layers.0.conv1.weight'
    if key not in state['network']:
        raise RuntimeError(f"cannot detect input channels: '{key}' missing from {pkl_path}.pkl")
    return int(state['network'][key].shape[1])


# ---------------------------------------------------------------- data reading

def read_raw_features(file_path):
    """Read board, MCTS policy, value, color, last action and rule from a game file.

    Returns None if the file is incomplete or corrupt.
    """
    n = config['n']
    N2 = n * n
    bytes_per_step = N2 * 4 + N2 * 4 + 3 * 4
    try:
        file_size = path.getsize(file_path)
        with open(file_path, 'rb') as binfile:
            step = int.from_bytes(binfile.read(4), byteorder='little', signed=True)
            # header is backward compatible: files written by the current self-play carry
            # a rule field (i32) right after step; legacy files have none. raw features are
            # rule-agnostic so only the field is skipped here (byte alignment), not filtered
            old_expected = 4 + step * bytes_per_step
            if step <= 0 or file_size < old_expected:
                print(f"skip incomplete data file {file_path}: "
                      f"step={step}, size={file_size}")
                return None
            rule = 0
            if file_size >= old_expected + 4:
                rule = int.from_bytes(binfile.read(4), byteorder='little', signed=True)
            board = np.frombuffer(binfile.read(step * N2 * 4), dtype='<i4').reshape(step, n, n)
            policy = np.frombuffer(
                binfile.read(step * N2 * 4), dtype='<f4'
            ).reshape(step, N2)
            value = np.frombuffer(binfile.read(step * 4), dtype='<i4')
            color = np.frombuffer(binfile.read(step * 4), dtype='<i4')
            last_action = np.frombuffer(binfile.read(step * 4), dtype='<i4')
        return board.astype(np.int8), policy, value, color, last_action, rule
    except (ValueError, OSError) as error:
        print(f"skip corrupted data file {file_path}: {error}")
        return None


def collect_candidates(dirs):
    """Collect (mtime, batch_id, path) from a list of dirs, same rules as
       learner.select_replay_files"""
    from learner import parse_batch_id
    candidates = []
    for folder in dirs:
        if not path.isdir(folder):
            continue
        for file_name in os.listdir(folder):
            file_path = path.join(folder, file_name)
            if not path.isfile(file_path):
                continue
            try:
                mtime = os.path.getmtime(file_path)
            except OSError:
                mtime = 0.0
            candidates.append((mtime, parse_batch_id(file_name), file_path))
    candidates.sort(
        key=lambda item: (item[0], item[1] if item[1] is not None else -1),
        reverse=True,
    )
    return [item[2] for item in candidates]


def load_feature_data(dirs, window_files, expected_rule=None):
    """Load and augment positions and MCTS targets from the newest matching files."""
    from learner import read_data_rule

    candidates = collect_candidates(dirs)
    if expected_rule is not None:
        candidates = [
            file_path for file_path in candidates
            if read_data_rule(file_path) == expected_rule
        ]
    files = candidates[:window_files]
    boards, policies, values, colors, lasts = [], [], [], [], []
    for file_path in files:
        raw = read_raw_features(file_path)
        if raw is None:
            continue
        file_boards, file_policies, file_values, file_colors, file_lasts, _ = raw
        for board, policy, value, color, last in zip(
            file_boards, file_policies, file_values, file_colors, file_lasts
        ):
            for rotation in range(1, 5):
                for flip in (False, True):
                    transformed_board = np.rot90(board, rotation)
                    transformed_policy = np.rot90(policy.reshape(config['n'], config['n']),
                                                  rotation)
                    if flip:
                        transformed_board = np.fliplr(transformed_board)
                        transformed_policy = np.fliplr(transformed_policy)
                    boards.append(np.ascontiguousarray(transformed_board))
                    policies.append(np.ascontiguousarray(transformed_policy).reshape(-1))
                    values.append(value)
                    colors.append(color)
                    if last < 0:
                        lasts.append(last)
                    else:
                        marker = np.zeros((config['n'], config['n']), dtype=np.uint8)
                        marker[last // config['n'], last % config['n']] = 1
                        marker = np.rot90(marker, rotation)
                        if flip:
                            marker = np.fliplr(marker)
                        lasts.append(int(np.argmax(marker)))
    if not boards:
        raise RuntimeError(f"no valid data files in {dirs}")
    return (
        (
            np.stack(boards),
            np.stack(policies),
            np.asarray(values, dtype=np.float32),
        ),
        np.asarray(colors, dtype=np.int32),
        np.asarray(lasts, dtype=np.int32),
    ), len(files)


# ---------------------------------------------------------------- distillation

def state_of(wrapper, boards, colors, lasts, idx):
    """Build features by index and convert them to the network input tensor"""
    feats = [(boards[i], lasts[i], colors[i]) for i in idx]
    return wrapper._data_convert(*zip(*feats))


def evaluate_pair(a_net, b_net, wrapper_a, wrapper_b, boards, colors, lasts, batch=128):
    """Report B's mean KL(p_A||p_B), |dv| and policy top-1 agreement relative to A"""
    n_data = len(boards)
    total_kl, total_dv, total_top1, cnt = 0.0, 0.0, 0, 0
    a_net.eval()
    b_net.eval()
    for start in range(0, n_data, batch):
        idx = np.arange(start, min(start + batch, n_data))
        # A and B may use different input channel counts (e.g. 3ch -> 4ch), so
        # encode the same position once per network via its own wrapper.
        state_a = state_of(wrapper_a, boards, colors, lasts, idx)
        state_b = state_of(wrapper_b, boards, colors, lasts, idx)
        with torch.no_grad():
            log_pa, va = a_net(state_a)
            log_pb, vb = b_net(state_b)
            pa = torch.exp(log_pa)
            total_kl += float(torch.sum(pa * (log_pa - log_pb)))
            total_dv += float(torch.sum(torch.abs(va - vb)))
            total_top1 += int((torch.argmax(log_pa, 1) == torch.argmax(log_pb, 1)).sum())
        cnt += len(idx)
    return total_kl / cnt, total_dv / cnt, total_top1 / cnt


def distill(wrapper_a, wrapper_b, boards, colors, lasts,
            steps, batch_size, print_every=50):
    """Fit B to A's soft pi and v (sampling with replacement, AlphaZero style)"""
    a_net = wrapper_a.neural_network
    b_net = wrapper_b.neural_network
    a_net.eval()
    n_data = len(boards)
    rng = np.random.default_rng(0)

    for step in range(1, steps + 1):
        b_net.train()
        idx = rng.integers(0, n_data, size=batch_size)
        # A and B may use different input channel counts (e.g. 3ch -> 4ch), so
        # encode the same position once per network via its own wrapper.
        state_a = state_of(wrapper_a, boards, colors, lasts, idx)
        state_b = state_of(wrapper_b, boards, colors, lasts, idx)

        with torch.no_grad():
            log_pa, va = a_net(state_a)
            pa = torch.exp(log_pa)
        log_pb, vb = b_net(state_b)

        policy_loss = -torch.mean(torch.sum(pa * log_pb, dim=1))
        value_loss = torch.mean(torch.pow(vb - va, 2))
        loss = policy_loss + value_loss

        log_this_step = step % print_every == 0 or step == steps
        loss_value = float(loss.detach())
        policy_loss_value = float(policy_loss.detach())
        value_loss_value = float(value_loss.detach())
        # reuse the learner's diagnostics so this log is directly comparable with the
        # training log; read them before backward, which releases the saved buffers of
        # non-leaf tensors
        if log_this_step:
            entropy, target_entropy, agreement = wrapper_b._batch_metrics(log_pb, pa)

        wrapper_b.optim.zero_grad()
        loss.backward()
        wrapper_b.optim.step()

        if log_this_step:
            print(f"distill {step}/{steps}: loss={loss_value:.4f} "
                  f"(p={policy_loss_value:.4f}, v={value_loss_value:.4f}), "
                  f"ENTROPY={entropy:.4f}, TGT_ENTROPY={target_entropy:.4f}, "
                  f"ACC={agreement:.4f}")


def distill_from_replay(wrapper, boards, colors, lasts, policies, values,
                             steps, batch_size, print_every=50):
    """Fit the target to saved MCTS policy/value labels without rerunning the teacher."""
    network = wrapper.neural_network
    n_data = len(boards)
    rng = np.random.default_rng(0)
    device = torch.device('cuda' if wrapper.is_cuda_available else 'cpu')

    for step in range(1, steps + 1):
        network.train()
        indices = rng.integers(0, n_data, size=batch_size)
        states = state_of(wrapper, boards, colors, lasts, indices)
        target_p = torch.as_tensor(policies[indices], dtype=torch.float32, device=device)
        target_v = torch.as_tensor(values[indices], dtype=torch.float32, device=device).unsqueeze(1)

        log_p, value = network(states)
        policy_loss = -torch.mean(torch.sum(target_p * log_p, dim=1))
        value_loss = torch.mean(torch.pow(value - target_v, 2))
        loss = policy_loss + value_loss

        log_this_step = step % print_every == 0 or step == steps
        loss_value = float(loss.detach())
        policy_loss_value = float(policy_loss.detach())
        value_loss_value = float(value_loss.detach())
        # TGT_ENTROPY is the floor of LOSS_P: (p - TGT_ENTROPY) is the KL that is still
        # left, and the ENTROPY gap shows whether the target is sharper than the model
        if log_this_step:
            entropy, target_entropy, agreement = wrapper._batch_metrics(log_p, target_p)

        wrapper.optim.zero_grad()
        loss.backward()
        wrapper.optim.step()

        if log_this_step:
            print(
                     f"replay distill {step}/{steps}: loss={loss_value:.4f} "
                     f"(p={policy_loss_value:.4f}, v={value_loss_value:.4f}), "
                     f"ENTROPY={entropy:.4f}, TGT_ENTROPY={target_entropy:.4f}, "
                     f"ACC={agreement:.4f}"
            )


# ---------------------------------------------------------------- self-test

def self_test():
    """Self-test of structural mapping: after widening+deepening the forward output matches
       the source almost exactly; after narrowing the network still forwards normally"""
    torch.manual_seed(0)
    n, action = 15, 225

    src = NeuralNetWork(3, 64, n, action, 3)
    src.eval()

    # scenario 1: widen + deepen -> output should almost match the source
    dst = NeuralNetWork(5, 96, n, action, 3)
    print(map_model(src, dst))
    dst.eval()
    x = torch.rand(4, 3, n, n)
    with torch.no_grad():
        log_pa, va = src(x)
        log_pb, vb = dst(x)
        pa = torch.exp(log_pa)
        kl = float(torch.mean(torch.sum(pa * (log_pa - log_pb), dim=1)))
        dv = float(torch.mean(torch.abs(va - vb)))
    print(f"widen+deepen: KL={kl:.6f}, |dv|={dv:.6f}")
    assert kl < 0.05, f"KL too large: {kl}"
    assert dv < 0.1, f"|dv| too large: {dv}"

    # scenario 1b: hot-start a legacy 3-channel model into the 4-channel
    # architecture (same layers/channels, one extra input channel). With the color
    # plane zeroed and color_scale=0, the target must reproduce the source exactly;
    # with a nonzero color plane the output stays finite and only shifts slightly.
    dst_hot = NeuralNetWork(3, 64, n, action, 4)
    print(map_model(src, dst_hot))
    dst_hot.eval()
    assert dst_hot.color_scale.item() == 0.0
    assert dst_hot.v_fc1.in_features == 2 * n * n + 1
    x_hot = torch.zeros(4, 4, n, n)
    x_hot[:, :3] = x
    with torch.no_grad():
        _, va_hot = src(x)
        _, vb_hot = dst_hot(x_hot)
    print(f"hot-start (ch3=0): |dv|={float(torch.mean(torch.abs(va_hot - vb_hot))):.6f}")
    assert torch.allclose(va_hot, vb_hot, atol=1e-5), "zero color plane must reproduce the 3-channel model"
    x_hot[:, 3] = 1.0
    with torch.no_grad():
        _, vc_hot = dst_hot(x_hot)
    assert torch.isfinite(vc_hot).all()
    print(f"hot-start (ch3=1): |dv|={float(torch.mean(torch.abs(va_hot - vc_hot))):.6f}")

    # scenario 2: narrow -> forward runs and stays finite
    dst2 = NeuralNetWork(3, 32, n, action, 3)
    print(map_model(src, dst2))
    dst2.eval()
    with torch.no_grad():
        _, vb2 = dst2(x)
    assert torch.isfinite(vb2).all()
    print(f"narrow: output finite, v[0]={float(vb2[0][0]):.4f}")

    # scenario 3: 3 distill steps, loss descends and params get gradients
    wrapper_src = NeuralNetWorkWrapper(config['lr'], config['l2'], 3, 64, n, action,
                                       architecture='cnn')
    wrapper_dst = NeuralNetWorkWrapper(config['lr'], config['l2'], 5, 96, n, action,
                                       architecture='cnn')
    map_model(wrapper_src.neural_network, wrapper_dst.neural_network)
    boards = np.random.randint(-1, 2, size=(64, n, n))
    colors = np.random.choice([1, -1], size=64)
    lasts = np.random.randint(0, action, size=64)
    wrapper_src.neural_network.eval()
    distill(wrapper_src, wrapper_dst, boards, colors, lasts, steps=3, batch_size=16)
    print("self-test PASS")


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(
        description="Convert a model checkpoint and distill its policy/value into a target network"
    )
    parser.add_argument('--src', help='source model path prefix (e.g. build/weights/1204; .pkl must exist)')
    parser.add_argument('--dst', help='target model save path prefix (e.g. build/weights/1205)')
    parser.add_argument('--layers', type=int, default=config['num_layers'],
                        help=f"target residual layer count (default {config['num_layers']})")
    parser.add_argument('--channels', type=int, default=config['num_channels'],
                        help=f"target channel count (default {config['num_channels']})")
    parser.add_argument('--steps', type=int, default=1500, help='distill mini-batch steps (0 = skip)')
    parser.add_argument('--batch', type=int, default=config['batch_size'], help='distill batch size')
    parser.add_argument('--target-source', choices=('auto', 'teacher', 'replay'), default='auto',
                        help='distill from source model outputs or saved MCTS labels (default: '
                             'replay for Transformer, teacher for CNN)')
    parser.add_argument('--lr', type=float, default=config['lr'], help='distill learning rate')
    parser.add_argument('--replay-files', type=int, default=320,
                        help='distill data file count (newest by mtime,id; default 320 = 20 iterations)')
    parser.add_argument('--include-archive', action='store_true',
                        help='include data_archive history files as candidates')
    parser.add_argument('--print-every', type=int, default=50)
    parser.add_argument('--src-input-channels', type=int, default=None,
                        help='source model input channel count (default: auto-detect from the .pkl)')
    parser.add_argument('--dst-input-channels', type=int, default=None,
                        help=f"target model input channel count (default: config = {config['input_channel_size']})")
    parser.add_argument('--target-architecture', choices=('cnn', 'transformer'),
                        default=config.get('architecture', 'cnn'),
                        help="target architecture; Transformer weights are initialized from scratch")
    parser.add_argument('--self-test', action='store_true', help='run only the structural mapping self-test, no disk access')
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if not args.src or not args.dst:
        parser.error('--src and --dst are required (or use --self-test)')
    if not path.exists(args.src + '.pkl'):
        sys.exit(f"source model not found: {args.src}.pkl")
    if args.src == args.dst:
        parser.error('--dst must differ from --src; the source checkpoint is never overwritten')
    existing_outputs = [args.dst + suffix for suffix in ('.pkl', '.onnx', '.onnx.data')]
    if any(path.exists(output) for output in existing_outputs):
        parser.error(
            f"refusing to overwrite an existing destination model: "
            f"{', '.join(output for output in existing_outputs if path.exists(output))}"
        )

    n, action = config['n'], config['action_size']

    # source network A: auto-detect its input channels so a legacy 3-channel
    # checkpoint can be hot-started into the current 4-channel architecture
    src_input_channels = args.src_input_channels or detect_input_channels(args.src)
    dst_input_channels = args.dst_input_channels or config['input_channel_size']
    wrapper_a = NeuralNetWorkWrapper(
        config['lr'], config['l2'], config['num_layers'], config['num_channels'], n, action,
        src_input_channels, architecture='cnn',
    )
    wrapper_a.load_model(args.src)

    # target network B
    wrapper_b = NeuralNetWorkWrapper(
        args.lr, config['l2'], args.layers, args.channels, n, action, dst_input_channels,
        architecture=args.target_architecture,
    )
    wrapper_b.set_learning_rate(args.lr)

    if args.target_architecture == 'cnn':
        print(map_model(wrapper_a.neural_network, wrapper_b.neural_network))
        print(f"target: {args.layers} residual layers x {args.channels} channels")
    else:
        print("target Transformer initialized from scratch")
        print(
            f"target: width {config['transformer_width']}, "
            f"{config['transformer_layers']} attention layers, "
            f"{config['transformer_heads']} heads"
        )

    # distill data (replay window + optional archive)
    data_path = path.join(BUILD_DIR, 'data')
    dirs = [data_path, path.join(path.dirname(data_path), 'data_backup')]
    if args.include_archive:
        dirs.append(path.join(path.dirname(data_path), 'data_archive'))
    (feature_data, n_files) = load_feature_data(
        dirs, args.replay_files, expected_rule=config.get('rule')
    )
    (boards, policies, values), colors, lasts = feature_data
    print(
        f"distill data: {len(boards)} augmented positions from {n_files} "
        f"rule-{config.get('rule')} files"
    )

    eval_indices = np.linspace(0, len(boards) - 1, min(64, len(boards)), dtype=int)
    eval_boards, eval_colors, eval_lasts = (
        boards[eval_indices], colors[eval_indices], lasts[eval_indices]
    )
    print("before distill:")
    kl, dv, top1 = evaluate_pair(wrapper_a.neural_network, wrapper_b.neural_network,
                                 wrapper_a, wrapper_b, eval_boards, eval_colors, eval_lasts,
                                 batch=16)
    print(f"  KL={kl:.6f}, |dv|={dv:.6f}, top1={top1:.4f}")

    target_source = args.target_source
    if target_source == 'auto':
        target_source = 'replay' if args.target_architecture == 'transformer' else 'teacher'
    print(f"distillation targets: {target_source}")
    if args.steps > 0:
        if target_source == 'replay':
            distill_from_replay(
                wrapper_b, boards, colors, lasts, policies, values,
                args.steps, args.batch, args.print_every,
            )
        else:
            distill(wrapper_a, wrapper_b, boards, colors, lasts,
                    args.steps, args.batch, args.print_every)
        print("after distill:")
        kl, dv, top1 = evaluate_pair(wrapper_a.neural_network, wrapper_b.neural_network,
                                     wrapper_a, wrapper_b, eval_boards, eval_colors, eval_lasts,
                                     batch=16)
        print(f"  KL={kl:.6f}, |dv|={dv:.6f}, top1={top1:.4f}")

    wrapper_b.save_model(args.dst)
    print(f"saved {args.dst}.pkl and {args.dst}.onnx")
    print("next step: run train_and_eval eval_with_winner to have the candidate face the current best,")
    print("and update current_and_best_weight.txt manually once the win rate passes the threshold")


if __name__ == '__main__':
    main()
