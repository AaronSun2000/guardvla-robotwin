"""Compatibility for torchrun on the original main checkout. No source edits."""
import os
import sys

from guard_robotwin import data, input_pipeline, train
from guard_robotwin.common import bootstrap, config, configure_tensorflow


class SpawnDataset(data.RawDataset):
    # main stores a local lambda, which cannot be pickled by DataLoader spawn.
    def __getstate__(self):
        return dict(self.__dict__, decode=None)

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.decode = data.decoder(self.c)


RANK_KEYS = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")
original_worker_init = input_pipeline.worker_init


def cpu_worker(index):
    for key in RANK_KEYS:
        os.environ.pop(key, None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    original_worker_init(index)


def main():
    # h200-support has native spawn handling and initializes NCCL before
    # importing Prismatic. Use its unmodified training path when available.
    if "__getstate__" not in vars(data.RawDataset):
        c = config(sys.argv[sys.argv.index("--config") + 1])
        bootstrap(c)
        configure_tensorflow()
        # Prismatic selects its logging backend on import. Suppress implicit
        # Accelerate group creation, then restore torchrun's environment.
        ranks = {k: os.environ.pop(k) for k in RANK_KEYS if k in os.environ}
        try:
            import prismatic.training.train_utils  # noqa: F401
        finally:
            os.environ.update(ranks)
        data.RawDataset = SpawnDataset
        input_pipeline.worker_init = cpu_worker
    train.main()


if __name__ == "__main__":
    main()
