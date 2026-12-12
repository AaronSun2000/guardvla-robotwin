"""Eight-GPU DDP SFT, original LIBERO forward/loss, full-state resume."""
import argparse
import contextlib
import json
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

from .common import bootstrap, config, dependency_report, digest, file_hash, read_json, seed_everything, source_symbols, verify_checkpoint, write_json


def train(c, manifest, group, output, resume=None):
    bootstrap(c)
    from .common import configure_tensorflow
    configure_tensorflow()
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.nn.parallel import DistributedDataParallel as DDP
    world, rank, local = (int(os.environ.get(k, d)) for k, d in [('WORLD_SIZE','1'),('RANK','0'),('LOCAL_RANK','0')])
    if world != c['world_size']:
        raise ValueError('Launch with torchrun and the configured world_size')
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    dist.init_process_group('nccl')

    # Import Prismatic after NCCL is initialized. Its logger constructs an
    # Accelerate PartialState at import time and reuses the existing group.
    from peft import LoraConfig, PeftModel, get_peft_model
    from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
    from .model import load_base, new_heads
    from .data import RawDataset
    from .input_pipeline import Batches, Collate, LazyTransform, worker_init
    output = Path(output).resolve()
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output/'environment.json', dependency_report())
    dist.barrier()
    seed_everything(c['train_seed'])
    if resume:
        old = read_json(Path(resume)/'metadata.json')
        verify_checkpoint(resume, old)
        c['vla_revision'] = c.get('vla_revision') or old['config'].get('vla_revision')
    model, processor = load_base(c, device)
    if resume:
        model = PeftModel.from_pretrained(model, Path(resume)/'adapter', is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=c['lora_rank'], lora_alpha=min(c['lora_rank'],16),
                     lora_dropout=c['lora_dropout'], target_modules='all-linear', init_lora_weights='gaussian'))
    head, proprio = new_heads(model, c, device)
    if c.get('gradient_checkpointing'):
        model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    data = RawDataset(manifest, c, LazyTransform(c, group))
    identity = digest({'config':{k:v for k,v in c.items() if k not in ('max_steps','save_freq','data_workers')},
                       'dataset_id':data.manifest['dataset_id'], 'group':group})
    ns = {'torch':torch, 'nn':nn, 'NUM_ACTIONS_CHUNK':c['action_chunk'], 'ACTION_DIM':14,
          'get_current_action_mask':get_current_action_mask, 'get_next_actions_mask':get_next_actions_mask}
    original = source_symbols('vla-scripts/finetune.py', ['run_forward_pass'], ns)['run_forward_pass']
    patches = model.vision_backbone.get_num_patches()*3+1

    class LossModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.vla, self.head, self.proprio = model, head, proprio

        def forward(self, batch):
            loss, _ = original(vla=self.vla, action_head=SimpleNamespace(module=self.head),
                noisy_action_projector=None, proprio_projector=self.proprio, batch=batch, action_tokenizer=None,
                device_id=device, use_l1_regression=True, use_diffusion=False, use_proprio=True,
                use_film=False, num_patches=patches)
            return loss

    module = LossModule().train()
    params = [p for p in module.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=c['learning_rate'])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[c['decay_step']], gamma=.1)
    step = 0
    if resume:
        if old['experiment_id'] != identity:
            raise ValueError('Resume data, group, world size or hyperparameters changed')
        heads = torch.load(Path(resume)/'heads.pt', map_location=device, weights_only=True)
        head.load_state_dict(heads['action_head']); proprio.load_state_dict(heads['proprio_projector'])
        state = torch.load(Path(resume)/'training_state.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        rng = state['rank_rng'][rank]
        random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch'])
        torch.cuda.set_rng_state(rng['cuda'], device)
        step = state['step']
        if step != old['step'] or step >= c['max_steps']:
            raise ValueError('Resume step mismatch or no remaining steps')
    ddp = DDP(module, device_ids=[local], find_unused_parameters=True, gradient_as_bucket_view=True)
    kwargs = dict(batch_sampler=Batches(len(data), c, rank, world, step),
                  collate_fn=Collate(c, processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id),
                  num_workers=c['data_workers'], pin_memory=True)
    if c['data_workers']:
        kwargs.update(multiprocessing_context='spawn', worker_init_fn=worker_init, persistent_workers=True, prefetch_factor=2)
    iterator = iter(torch.utils.data.DataLoader(data, **kwargs))
    meta = dict(config=c, dataset_id=data.manifest['dataset_id'], experiment_id=identity, model_group=group,
                statistics=data.manifest['statistics'], effective_batch_size=c['batch_size']*c['grad_accumulation_steps']*world)
    if rank == 0:
        write_json(output/'run.json', meta)
    log = (output/f'train-rank{rank}.jsonl').open('x', buffering=1)
    try:
        while step < c['max_steps']:
            torch.cuda.synchronize(); started=time.perf_counter(); data_seconds=0.; total=0.
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            for micro in range(c['grad_accumulation_steps']):
                fetched=time.perf_counter(); batch=next(iterator); data_seconds+=time.perf_counter()-fetched
                batch={k:v.to(device, non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
                sync = contextlib.nullcontext() if micro == c['grad_accumulation_steps']-1 else ddp.no_sync()
                with sync:
                    loss=ddp(batch)
                    if not torch.isfinite(loss): raise FloatingPointError('Non-finite SFT loss')
                    (loss/c['grad_accumulation_steps']).backward()
                total += loss.item()/c['grad_accumulation_steps']
            if not all(torch.isfinite(p.grad).all() for p in params if p.grad is not None):
                raise FloatingPointError('Non-finite SFT gradient')
            optimizer.step(); scheduler.step(); step+=1
            torch.cuda.synchronize(); elapsed=time.perf_counter()-started
            mean=torch.tensor(total,device=device); dist.all_reduce(mean); mean/=world
            row=dict(step=step,loss=mean.item(),seconds=elapsed,data_wait_seconds=data_seconds,
                     data_workers=kwargs['num_workers'], effective_batch_size=meta['effective_batch_size'],
                     lr=scheduler.get_last_lr()[0],
                     peak_cuda_bytes=torch.cuda.max_memory_allocated())
            log.write(json.dumps(row)+'\n')
            if rank==0: print(json.dumps(row),flush=True)
            if step%c['save_freq']==0 or step==c['max_steps']:
                rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device))
                all_rng=[None]*world;dist.all_gather_object(all_rng,rng)
                if rank==0:
                    dest=output/f'step-{step:07d}';dest.mkdir(exist_ok=False)
                    model.save_pretrained(dest/'adapter');processor.save_pretrained(dest/'processor')
                    torch.save(dict(action_head=head.state_dict(),proprio_projector=proprio.state_dict()),dest/'heads.pt')
                    torch.save(dict(step=step,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),rank_rng=all_rng),dest/'training_state.pt')
                    hashes={str(p.relative_to(dest)):file_hash(p) for p in dest.rglob('*') if p.is_file()}
                    write_json(dest/'metadata.json',dict(meta,step=step,weights_sha256=hashes))
                dist.barrier()
    finally:
        log.close()
        dist.destroy_process_group()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','manifest','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--group',choices=['Clean','Watermarked','Other'],required=True)
    p.add_argument('--resume')
    p.add_argument('--data-workers', type=int, help='Override the number of CPU data workers (0 uses the training process)')
    args = p.parse_args()
    if args.data_workers is not None and args.data_workers < 0:
        p.error('--data-workers must be non-negative')
    c = config(args.config)
    if args.data_workers is not None:
        c['data_workers'] = args.data_workers
    train(c, args.manifest, args.group, args.output, args.resume)


if __name__=='__main__':main()
