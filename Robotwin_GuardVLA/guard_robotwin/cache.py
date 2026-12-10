"""Decode/resize once to separate uncompressed HDF5 files; preserve source files."""
import argparse
import shutil
from pathlib import Path

from .common import config, file_hash, write_json
from .data import decoder, rgb_frame


def cache(c, raw, instructions, output):
    import h5py
    import numpy as np
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    (output/'data').mkdir();shutil.copytree(instructions,output/'instructions')
    decode=decoder(c);sources={}
    for path in sorted(Path(raw).glob('episode*.hdf5')):
        sources[path.name]=file_hash(path)
        with h5py.File(path) as src,h5py.File(output/'data'/path.name,'x') as dst:
            dst.create_dataset('joint_action/vector',data=src['joint_action/vector'][:])
            for camera in c['cameras']:
                name=f'observation/{camera}/rgb';frames=src[name]
                target=dst.create_dataset(name,shape=(len(frames),c['image_size'],c['image_size'],3),dtype=np.uint8)
                for t,frame in enumerate(frames):target[t]=rgb_frame(frame,decode,c['image_size'])
    if not sources:raise ValueError('No episodes to cache')
    write_json(output/'source_hashes.json',sources)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','raw','instructions','output'):p.add_argument('--'+name,required=True)
    a=p.parse_args();cache(config(a.config),a.raw,a.instructions,a.output)
