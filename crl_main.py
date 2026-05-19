import os
import time
import random
import itertools

import torch
import numpy as np
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from quivercrl.model.model import ConvNextModel
from quivercrl.model.criterion import NT_Xent
from quivercrl.dataset.dataset import CRLDataSet
from quivercrl.utils.utils import (
    make_loss_curve_figure,
    time_to_str,
    save_checkpoint,
    ddp_setup,
    generate_noise_samples)


def get_training_objects(args: dict, world_size: int):

    labels = []
    indices = []
    for i, drug_index in enumerate(args["drugs_indices"]):
        labels += [args["drug_labels"][i] for _ in drug_index]
        indices += drug_index

    tmp = list(zip(labels, indices))
    random.shuffle(tmp)
    labels, indices = zip(*tmp)
    n_total = len(indices)

    tr_indices = indices[:int(0.9 * n_total * args["fraction_to_analyze"])]
    tr_labels = labels[:int(0.9 * n_total * args["fraction_to_analyze"])]
    vl_indices = indices[int(0.9 * n_total * args["fraction_to_analyze"]):
                         int(1.0 * n_total * args["fraction_to_analyze"])]
    vl_labels = labels[int(0.9 * n_total * args["fraction_to_analyze"]):
                         int(1.0 * n_total * args["fraction_to_analyze"])]

    print("\nCRL number of training and validation data points: ",
          f"{len(tr_indices)}, {len(vl_indices)} (of {n_total})")

    args['noise'] = generate_noise_samples(
        args['filename'], 
        args['n_noise_samples'],
        args['hp_lambda'])

    tr_dataset = CRLDataSet(
        tr_indices,
        tr_labels,
        args)

    vl_dataset = CRLDataSet(
        vl_indices,
        tr_labels,
        args)

    concatenatedSFT = args["sft_features"] if args["concat_sft_in_crl"] else 0
    model = ConvNextModel(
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

    criterion = NT_Xent(
        args["crl_batch_size"],
        args["NT-Xent_temperature"],
        world_size
    )

    return tr_dataset, vl_dataset, model, criterion


def train(gpu_id: int,
          world_size: int,
          tr_dataset: torch.utils.data.Dataset,
          vl_dataset: torch.utils.data.Dataset,
          model: torch.nn.Module,
          criterion: torch.nn.Module,
          args: dict):

    model = model.to(gpu_id)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=float(args["crl_lr"]))

    if world_size > 1:
        ddp_setup(gpu_id, world_size)
        tr_sampler = torch.utils.data.distributed.DistributedSampler(
            tr_dataset, shuffle=True
        )
        vl_sampler = torch.utils.data.distributed.DistributedSampler(
            vl_dataset, shuffle=True
        )
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[gpu_id])

    else:
        tr_sampler = None
        vl_sampler = None

    tr_loader = torch.utils.data.DataLoader(
        tr_dataset,
        batch_size=args["crl_batch_size"],
        shuffle=(tr_sampler is None),
        drop_last=True,
        num_workers=args["workers"],
        sampler=tr_sampler,
    )
    vl_loader = torch.utils.data.DataLoader(
        vl_dataset,
        batch_size=args["crl_batch_size"],
        shuffle=(vl_sampler is None),
        drop_last=True,
        num_workers=args["workers"],
        sampler=vl_sampler,
    )

    if gpu_id == 0:
        tr_loss_list = []
        vl_loss_list = []
        vl_best_loss = np.inf
        best_epoch = 0
        os.makedirs(os.path.join(args["crl_out_dir"], 'losses'), exist_ok=True)

    for epoch in range(args['crl_epochs']):
        if gpu_id == 0:
            start_time = time.time()
            print(f"CRL Epoch [{epoch + 1}/{args['crl_epochs']}]:")
            tr_epoch_loss = 0
            vl_epoch_loss = 0

        if tr_sampler is not None:
            tr_sampler.set_epoch(epoch)

        if vl_sampler is not None:
            vl_sampler.set_epoch(epoch)

        model.train()
        for step, (x_i, x_j, label, features) in enumerate(tr_loader):
            optimizer.zero_grad()

            x_i = x_i.cuda(gpu_id, non_blocking=True)
            x_j = x_j.cuda(gpu_id, non_blocking=True)
            features = features.cuda(gpu_id, non_blocking=True)

            if args["use_labels_in_crl"]:
                similar_pairs = torch.where(x_i==x_i[0])[0]
                idx = similar_pairs[torch.randint(len(similar_pairs), size=(1,))[0]]
                x_i[0, :], x_i[idx, :] = x_i[idx, :].clone(), x_i[0, :].clone()

            if args["concat_sft_in_crl"]:
                if world_size > 1:
                    x_i = model.module.encoder(x_i)
                    x_j = model.module.encoder(x_j)
                    x_i = torch.cat((x_i, features), 1)
                    x_j = torch.cat((x_j, features), 1)
                    z_i = model.module.head(x_i)
                    z_j = model.module.head(x_j)
                else:
                    x_i = model.encoder(x_i)
                    x_j = model.encoder(x_j)
                    x_i = torch.cat((x_i, features), 1)
                    x_j = torch.cat((x_j, features), 1)
                    z_i = model.head(x_i)
                    z_j = model.head(x_j)
            else:
                z_i, z_j = model(x_i, x_j)

            loss = criterion(z_i, z_j)

            loss.backward()
            optimizer.step()

            if gpu_id == 0:
                tr_epoch_loss += loss.item()
                print(f"\r\tTraining Step [{step+1}/{len(tr_loader)}]\t",
                      f"Loss:{round(loss.item(), 5)}",
                      end="", flush=True)

        model.eval()
        with torch.no_grad():
            for step, (x_i, x_j, label, features) in enumerate(vl_loader):

                x_i = x_i.cuda(gpu_id, non_blocking=True)
                x_j = x_j.cuda(gpu_id, non_blocking=True)
                features = features.cuda(gpu_id, non_blocking=True)

                if args["use_labels_in_crl"]:
                    similar_pairs = torch.where(x_i==x_i[0])[0]
                    idx = similar_pairs[torch.randint(len(similar_pairs), size=(1,))[0]]
                    x_i[0, :], x_i[idx, :] = x_i[idx, :].clone(), x_i[0, :].clone()

                if args["concat_sft_in_crl"]:
                    if world_size > 1:
                        x_i = model.module.encoder(x_i)
                        x_j = model.module.encoder(x_j)
                        x_i = torch.cat((x_i, features), 1)
                        x_j = torch.cat((x_j, features), 1)
                        z_i = model.module.head(x_i)
                        z_j = model.module.head(x_j)
                    else:
                        x_i = model.encoder(x_i)
                        x_j = model.encoder(x_j)
                        x_i = torch.cat((x_i, features), 1)
                        x_j = torch.cat((x_j, features), 1)
                        z_i = model.head(x_i)
                        z_j = model.head(x_j)

                else:
                    z_i, z_j = model(x_i, x_j)

                loss = criterion(z_i, z_j)

                if gpu_id == 0:
                    vl_epoch_loss += loss.item()
                    print(f"\r\tValidation Step [{step+1}/{len(vl_loader)}]\t",
                          f"Loss:{round(loss.item(), 5)}",
                          end="", flush=True)

        if gpu_id == 0:
            tr_loss_list.append(tr_epoch_loss / len(tr_loader))
            vl_loss_list.append(vl_epoch_loss / len(vl_loader))

            save_checkpoint(
                model,
                optimizer,
                f"checkpoint_{str(epoch).zfill(4)}.pt",
                os.path.join(args["crl_out_dir"], 'checkpoints'))

            if vl_epoch_loss <= vl_best_loss:
                best_epoch = epoch
                vl_best_loss = vl_epoch_loss
                save_checkpoint(
                    model,
                    optimizer,
                    "checkpoint_best.pt",
                    os.path.join(args["crl_out_dir"], 'checkpoints'))

            np.save(
                os.path.join(
                    args["crl_out_dir"], 'losses', 'training_loss.npy'),
                tr_loss_list)
            np.save(
                os.path.join(
                    args["crl_out_dir"], 'losses', 'validation_loss.npy'),
                vl_loss_list)

            make_loss_curve_figure(
                os.path.join(args["crl_out_dir"], 'losses'),
                tr_loss_list, vl_loss_list,
                world_size, args["crl_batch_size"], best_epoch)

            print(f"\r\tTraining Loss: {round(tr_loss_list[-1], 5)}\t",
                  f"Validation Loss: {round(vl_loss_list[-1], 5)}\t",
                  f"Time: {time_to_str(time.time() - start_time)}")

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def crl_main(args: dict, world_size: int):

    tr_dataset, vl_dataset, model, criterion = \
        get_training_objects(args, world_size)

    if world_size > 1:
        mp.spawn(
            train,
            args=(world_size, tr_dataset, vl_dataset, model, criterion, args),
            nprocs=world_size, join=True)
    else:
        train(0, world_size, tr_dataset, vl_dataset, model, criterion, args)
