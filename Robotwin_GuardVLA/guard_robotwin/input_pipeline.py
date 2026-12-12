"""Spawn-safe CPU workers; sampling and image randomness are resume-stable."""
import os
import random


class LazyTransform:
    def __init__(self, config, group):
        self.config, self.group = config, group
        self.transform = None

    def __call__(self, batch):
        if self.transform is None:
            from .common import bootstrap, configure_tensorflow
            bootstrap(self.config)
            configure_tensorflow()
            from .data import make_transform
            from transformers import AutoTokenizer
            from prismatic.extern.hf.processing_prismatic import PrismaticProcessor, PrismaticImageProcessor
            processor = PrismaticProcessor(PrismaticImageProcessor.from_pretrained(self.config["vla_path"], revision=self.config.get("vla_revision")), AutoTokenizer.from_pretrained(self.config["vla_path"], revision=self.config.get("vla_revision")))
            self.transform = make_transform(self.config, processor, self.group)
        if batch.get("_draw_seed") is not None:
            random.seed(batch["_draw_seed"])
        return self.transform(batch)


def worker_init(_):
    # DataLoader subprocesses must stay outside the parent torchrun group.
    for variable in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE"):
        os.environ.pop(variable, None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_num_threads(1)
    # Workers never initialize CUDA, including TensorFlow's GPU allocator.
    from .common import configure_tensorflow
    configure_tensorflow()


class Batches:
    def __init__(self, length, config, rank, world, start):
        self.length, self.c, self.rank, self.world, self.start = length, config, rank, world, start

    def __len__(self):
        return (self.c['max_steps'] - self.start) * self.c['grad_accumulation_steps']

    def __iter__(self):
        import torch
        c = self.c
        for step in range(self.start, c['max_steps']):
            g = torch.Generator().manual_seed(c['train_seed'] + step)
            rows = torch.randint(self.length, (c['grad_accumulation_steps'], self.world, c['batch_size']), generator=g)
            for micro, row in enumerate(rows):
                yield [(int(index), c['train_seed'] + (((step*c['grad_accumulation_steps']+micro)*self.world+self.rank)*c['batch_size']+j))
                       for j, index in enumerate(row[self.rank])]


class Collate:
    def __init__(self, config, max_length, pad_id):
        self.c, self.max_length, self.pad_id = config, max_length, pad_id

    def __call__(self, rows):
        from .common import bootstrap
        bootstrap(self.c)
        from prismatic.util.data_utils import PaddedCollatorForActionPrediction
        result = PaddedCollatorForActionPrediction(self.max_length, self.pad_id)(rows)
        result['proprio'] = result['proprio'].reshape(len(rows), 14)
        return result
