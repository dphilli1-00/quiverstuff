import os
import time
import random

import torch
import numpy as np
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


from quivercrl.model.model import ConvNextModel, MLPClassifier
from quivercrl.dataset.dataset import MLPDataset
from quivercrl.utils.utils import (
    make_loss_curve_figure,
    time_to_str,
    save_checkpoint,
    ddp_setup,
    make_confusion_matrix_heatmap)


def get_training_objects(args):

    checkpoint_name = "checkpoint_best.pt" if args["mlp_train_use_best_crl"] \
        else f"checkpoint_{str(args['crl_epochs'] - 1).zfill(4)}.pt"

    args["crl_checkpoint_path"] = os.path.join(
        args["crl_out_dir"], 'checkpoints', checkpoint_name)

    labels = []
    indices = []
    for i, drug_index in enumerate(args["drugs_indices"]):
        labels += [args["drug_labels"][i] for _ in drug_index]
        indices += drug_index

    tmp = list(zip(labels, indices))
    random.shuffle(tmp)
    labels, indices = zip(*tmp)
    n_total = len(indices)

    tr_indices = indices[:int(0.8 * n_total * args["fraction_to_analyze"])]
    tr_labels = labels[:int(0.8 * n_total * args["fraction_to_analyze"])]

    vl_indices = indices[int(0.8 * n_total * args["fraction_to_analyze"]):
                         int(0.9 * n_total * args["fraction_to_analyze"])]
    vl_labels = labels[int(0.8 * n_total * args["fraction_to_analyze"]):
                       int(0.9 * n_total * args["fraction_to_analyze"])]

    ts_indices = indices[int(0.9 * n_total * args["fraction_to_analyze"]):
                         int(1.0 * n_total * args["fraction_to_analyze"])]
    ts_labels = labels[int(0.9 * n_total * args["fraction_to_analyze"]):
                       int(1.0 * n_total * args["fraction_to_analyze"])]

    print("\nMLP number of training, validation and test data points: ",
          f"{len(tr_indices)}, {len(vl_indices)}, {len(ts_indices)}",
          f"( of {n_total})")

    tr_dataset = MLPDataset(
        tr_indices,
        tr_labels,
        args)

    vl_dataset = MLPDataset(
        vl_indices,
        vl_labels,
        args)

    ts_dataset = MLPDataset(
        ts_indices,
        ts_labels,
        args)

    concatenatedSFT = args["sft_features"] if args["concat_sft_in_crl"] else 0
    crl_model = ConvNextModel(
        inChannels=args["ConvNext_in_channels"],
        stemChannels=args["ConvNext_stem_channels"],
        stemKernelSize=args["ConvNext_stem_kernel_size"],
        widths=args["ConvNext_widths"],
        depths=args["ConvNext_depths"],
        headOutChannels=args["crl_head_out_channels"],
        headOutFeatures=args["crl_head_out_features"],
        concatenatedSFT=concatenatedSFT,
        projectionDim=args["crl_projection_head_dim"],
        expansion=args["ConvNext_expansion"],
    )

    crl_checkpoint = torch.load(args["crl_checkpoint_path"])
    crl_model.load_state_dict(crl_checkpoint['model_state_dict'])

    addedSFT = args["sft_features"] if args["use_sft_to_train_mlp"] else 0
    mlp_model = MLPClassifier(
        args["crl_head_out_channels"] * args["crl_head_out_features"] + addedSFT,
        args["mlp_hidden_layers"],
        len(args["drugs"])
    )

    criterion = torch.nn.CrossEntropyLoss()

    return tr_dataset, vl_dataset, ts_dataset, crl_model, mlp_model, criterion


def train(gpu_id: int,
          world_size: int,
          tr_dataset: torch.utils.data.Dataset,
          vl_dataset: torch.utils.data.Dataset,
          crl_model: torch.nn.Module,
          mlp_model: torch.nn.Module,
          criterion: torch.nn.Module,
          args: dict):

    crl_model = crl_model.to(gpu_id)
    crl_model.eval()
    for param in crl_model.parameters():
        param.requires_grad = False

    mlp_model = mlp_model.to(gpu_id)

    optimizer = torch.optim.Adam(
        mlp_model.parameters(), lr=float(args["mlp_lr"]))

    if world_size > 1:
        ddp_setup(gpu_id, world_size)
        tr_sampler = torch.utils.data.distributed.DistributedSampler(
            tr_dataset, shuffle=True
        )
        vl_sampler = torch.utils.data.distributed.DistributedSampler(
            vl_dataset, shuffle=True
        )
        mlp_model = DDP(mlp_model, device_ids=[gpu_id])
    else:
        tr_sampler = None
        vl_sampler = None

    tr_loader = torch.utils.data.DataLoader(
        tr_dataset,
        batch_size=args["mlp_batch_size"],
        shuffle=(tr_sampler is None),
        drop_last=False,
        num_workers=args["workers"],
        sampler=tr_sampler,
    )
    vl_loader = torch.utils.data.DataLoader(
        vl_dataset,
        batch_size=args["mlp_batch_size"],
        shuffle=(vl_sampler is None),
        drop_last=False,
        num_workers=args["workers"],
        sampler=vl_sampler,
    )

    if gpu_id == 0:
        tr_loss_list = []
        vl_loss_list = []
        vl_best_loss = np.inf
        best_epoch = 0

    for epoch in range(args['mlp_epochs']):

        if gpu_id == 0:
            start_time = time.time()
            tr_epoch_loss = 0
            vl_epoch_loss = 0
            print(f"MLP Epoch [{epoch + 1}/{args['mlp_epochs']}]:")

        if tr_sampler is not None:
            tr_sampler.set_epoch(epoch)

        if vl_sampler is not None:
            vl_sampler.set_epoch(epoch)

        mlp_model.train()
        for step, (x, y, features) in enumerate(tr_loader):
            optimizer.zero_grad()
            x = x.cuda(gpu_id, non_blocking=True)
            y = y.cuda(gpu_id, non_blocking=True)
            features = features.cuda(gpu_id, non_blocking=True)

            x = torch.unsqueeze(x, 1)
            x = crl_model.encoder(x).detach()
            if not args["encoder_output"]:
                if args["concat_sft_in_crl"]:
                    x = orch.cat((x, features), 1)
                x = crl_model.head.linear_layer(x).detach()

            if args["use_sft_to_train_mlp"]:
                x = torch.cat((x, features), 1)

            y_hat = mlp_model(x)
            loss = criterion(y_hat, y)

            loss.backward()
            optimizer.step()

            if dist.is_available() and dist.is_initialized():
                loss = loss.data.clone()
                dist.all_reduce(loss.div_(dist.get_world_size()))

            if gpu_id == 0:
                tr_epoch_loss += loss.item()
                print(f"\r\tTraining Step [{step+1}/{len(tr_loader)}]\t",
                      f"Loss:{round(loss.item(), 5)}",
                      end="", flush=True)

        mlp_model.eval()
        with torch.no_grad():
            for step, (x, y, features) in enumerate(vl_loader):
                x = x.cuda(gpu_id, non_blocking=True)
                y = y.cuda(gpu_id, non_blocking=True)
                features = features.cuda(gpu_id, non_blocking=True)

                x = torch.unsqueeze(x, 1)
                x = crl_model.encoder(x).detach()
                if not args["encoder_output"]:
                    if args["concat_sft_in_crl"]:
                        x = orch.cat((x, features), 1)
                    x = crl_model.head.linear_layer(x).detach()

                if args["use_sft_to_train_mlp"]:
                    x = torch.cat((x, features), 1)

                y_hat = mlp_model(x)
                loss = criterion(y_hat, y)

                if dist.is_available() and dist.is_initialized():
                    loss = loss.data.clone()
                    dist.all_reduce(loss.div_(dist.get_world_size()))

                if gpu_id == 0:
                    vl_epoch_loss += loss.item()
                    print(f"\r\tValidation Step [{step+1}/{len(vl_loader)}]\t",
                          f"Loss:{round(loss.item(), 5)}",
                          end="", flush=True)

        if gpu_id == 0:
            tr_loss_list.append(tr_epoch_loss / len(tr_loader))
            vl_loss_list.append(vl_epoch_loss / len(vl_loader))

            save_checkpoint(
                mlp_model,
                optimizer,
                f"checkpoint_{str(epoch).zfill(4)}.pt",
                os.path.join(args["mlp_out_dir"], 'checkpoints'))

            if vl_epoch_loss <= vl_best_loss:
                best_epoch = epoch
                vl_best_loss = vl_epoch_loss
                save_checkpoint(
                    mlp_model,
                    optimizer,
                    "checkpoint_best.pt",
                    os.path.join(args["mlp_out_dir"], 'checkpoints'))

            os.makedirs(os.path.join(args["mlp_out_dir"], 'losses'),
                        exist_ok=True)

            np.save(
                os.path.join(
                    args["mlp_out_dir"], 'losses', 'training_loss.npy'),
                tr_loss_list)
            np.save(
                os.path.join(
                    args["mlp_out_dir"], 'losses', 'validation_loss.npy'),
                vl_loss_list)

            make_loss_curve_figure(
                os.path.join(args["mlp_out_dir"], 'losses'),
                tr_loss_list, vl_loss_list,
                world_size, args["mlp_batch_size"], best_epoch)

            print(f"\r\tTraining Loss: {round(tr_loss_list[-1], 5)}\t",
                  f"Validation Loss: {round(vl_loss_list[-1], 5)}\t",
                  f"Time: {time_to_str(time.time() - start_time)}")

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def prepare_test(args: dict):
    checkpoint_name = "checkpoint_best.pt" if args["test_use_best_mlp"] \
        else f"checkpoint_{str(args['mlp_epochs'] - 1).zfill(4)}.pt"

    args["mlp_checkpoint_path"] = os.path.join(
        args["mlp_out_dir"], 'checkpoints', checkpoint_name)

    addedSFT = args["sft_features"] if args["use_sft_to_train_mlp"] else 0
    mlp_model = MLPClassifier(
        args["crl_head_out_channels"] * args["crl_head_out_features"] + addedSFT,
        args["mlp_hidden_layers"],
        len(args["drugs"])
    )

    mlp_checkpoint = torch.load(args["mlp_checkpoint_path"])
    mlp_model.load_state_dict(mlp_checkpoint['model_state_dict'])

    return mlp_model


def test(gpu_id: int,
         world_size: int,
         ts_dataset: torch.utils.data.Dataset,
         crl_model: torch.nn.Module,
         mlp_model: torch.nn.Module,
         args: dict):

    crl_model = crl_model.to(gpu_id)
    crl_model.eval()

    mlp_model = mlp_model.to(gpu_id)
    mlp_model.eval()

    if world_size > 1:
        ddp_setup(gpu_id, world_size)
        ts_sampler = torch.utils.data.distributed.DistributedSampler(
            ts_dataset, shuffle=False)
    else:
        ts_sampler = None

    ts_loader = torch.utils.data.DataLoader(
        ts_dataset,
        batch_size=args["mlp_batch_size"],
        shuffle=False,
        drop_last=False,
        num_workers=args["workers"],
        sampler=ts_sampler)

    n_classes = len(args["drugs"])
    threshold_p = min(2 / n_classes, 1/2)
    cm_argmax = torch.zeros(n_classes, n_classes).to(gpu_id)
    cm_argsmax = torch.zeros(n_classes, n_classes).to(gpu_id)
    cm_confident_argmax = torch.zeros(n_classes, n_classes).to(gpu_id)

    with torch.no_grad():
        for _, (x, label, features) in enumerate(ts_loader):
            x = x.cuda(gpu_id, non_blocking=True)
            label = label.cuda(gpu_id, non_blocking=True)
            features = features.cuda(gpu_id, non_blocking=True)

            x = torch.unsqueeze(x, 1)
            x = crl_model.encoder(x).detach()
            if not args["encoder_output"]:
                if args["concat_sft_in_crl"]:
                    x = orch.cat((x, features), 1)
                x = crl_model.head.linear_layer(x).detach()

            if args["use_sft_to_train_mlp"]:
                x = torch.cat((x, features), 1)

            pred = mlp_model(x)
            arg_sort = torch.argsort(-pred, dim=1)

            for i, label_i in enumerate(label.squeeze()):
                most_likely_pred_i = arg_sort[i, 0]
                most_likely_pred_p = pred[i, most_likely_pred_i]
                second_most_likely_pred_p = pred[i, arg_sort[i, 1]]
                # Only most likely
                if most_likely_pred_p > threshold_p:
                    cm_argmax[label_i, most_likely_pred_i] += 1
                # Only most likely if no other prediction is close
                    if most_likely_pred_p > 2 * second_most_likely_pred_p:
                        cm_confident_argmax[label_i, most_likely_pred_i] += 1
                # All above threshold
                for jth_likely_pred_i in arg_sort[i, :]:
                    if pred[i, jth_likely_pred_i] <= threshold_p:
                        break
                    cm_argsmax[label_i, jth_likely_pred_i] += 1

    if dist.is_available() and dist.is_initialized() and world_size > 1:
        cm_argmax_list = [
            torch.zeros_like(cm_argmax) for _ in range(world_size)
            ]
        cm_argsmax_list = [
            torch.zeros_like(cm_argsmax) for _ in range(world_size)
            ]
        cm_confident_argmax_list = [
            torch.zeros_like(cm_confident_argmax) for _ in range(world_size)
            ]

        dist.all_gather(cm_argmax_list, cm_argmax)
        dist.all_gather(cm_argsmax_list, cm_argsmax)
        dist.all_gather(cm_confident_argmax_list, cm_confident_argmax)

        if gpu_id == 0:
            cm_argmax = sum(cm_argmax_list)
            cm_argsmax = sum(cm_argsmax_list)
            cm_confident_argmax = sum(cm_confident_argmax_list)

    if gpu_id == 0:
        np.save(
            os.path.join(
                args["mlp_out_dir"], 'losses', 'cm_argmax.npy'),
            cm_argmax.cpu().numpy())
        np.save(
            os.path.join(
                args["mlp_out_dir"], 'losses', 'cm_argsmax.npy'),
            cm_argsmax.cpu().numpy())
        np.save(
            os.path.join(
                args["mlp_out_dir"], 'losses', 'cm_confident_argmax.npy'),
            cm_confident_argmax.cpu().numpy())

        make_confusion_matrix_heatmap(
            cm_argmax.cpu().numpy(),
            args["drug_names"],
            'Argmax_Confusion_Matrix',
            os.path.join(args["mlp_out_dir"], 'losses'))

        make_confusion_matrix_heatmap(
            cm_argsmax.cpu().numpy(),
            args["drug_names"],
            'Argsmax_Confusion_Matrix',
            os.path.join(args["mlp_out_dir"], 'losses'))

        make_confusion_matrix_heatmap(
            cm_confident_argmax.cpu().numpy(),
            args["drug_names"],
            'Confident_Argmax_Confusion_Matrix',
            os.path.join(args["mlp_out_dir"], 'losses'))

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def mlp_main(args: dict, world_size: int):

    tr_dataset, vl_dataset, ts_dataset, crl_model, mlp_model, criterion = \
        get_training_objects(args)

    if world_size > 1:
        mp.spawn(
            train,
            args=(world_size, tr_dataset, vl_dataset,
                  crl_model, mlp_model, criterion, args),
            nprocs=world_size, join=True)
    else:
        train(0, world_size, tr_dataset, vl_dataset,
              crl_model, mlp_model, criterion, args)

    mlp_model = prepare_test(args)

    if world_size > 1:
        mp.spawn(test,
                 args=(world_size, ts_dataset, crl_model,
                       mlp_model, args),
                 nprocs=world_size, join=True)
    else:
        test(0, world_size, ts_dataset, crl_model,
             mlp_model, args)
